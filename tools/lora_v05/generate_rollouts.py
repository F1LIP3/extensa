#!/usr/bin/env python3
"""Local GPU on-policy rollout generator for Extensa v05.

Drives a local `extensa serve` OpenAI-compatible HTTP endpoint asynchronously
(configurable concurrency, T=0.7, multi-turn tool loop, native `<think>`
preservation), executes canonical sandbox actions inside isolated backends
(Bubblewrap / Docker / strict subprocess fallback), performs post-hoc binary
execution verification, scores grace-zone effort-scaled efficiency rewards, and
emits:
  - grpo_groups.jsonl  (filtered DAPO groups with std(R) >= 0.05)
  - dpo_pairs.jsonl    (contrastive (y_w, y_l) pairs: 70% pass-vs-fail, 30% concise-vs-bloated)

Use --dry-run or --self-test to exercise the full pipeline without a live server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schemas import (  # noqa: E402
    build_messages,
    convert_canonical_to_harness_call,
    get_tool_schemas,
    normalize_tool_call,
)
from failure_reflection import (  # noqa: E402
    build_opsd_reflections,
    build_reflection_traces,
    sanitize_diagnostic,
)

# Grace-zone length bounds per effort (track2-lora-v05.md section 2.4A).
GRACE_BOUNDS: dict[str, tuple[int, int]] = {
    "off": (800, 4000),
    "low": (2000, 10000),
    "high": (5000, 20000),
    "xhigh": (10000, 40000),
}

LAMBDA_LEN = 0.20
LAMBDA_TOOL = 0.15
LAMBDA_SLOP = 0.05
LAMBDA_FMT = 0.15
N_MAX_CALLS = 24
SLOP_WORD_LIMIT = 250
DAPO_MIN_STD = 0.05
DPO_CONCISE_MARGIN = 0.08


def _first_token_temp(base_temperature: float, rollout_idx: int, group_size: int) -> float:
    """Spread the prefix temperature deterministically across a rollout group."""
    if group_size <= 1:
        return base_temperature
    position = rollout_idx / float(group_size - 1)
    return max(0.01, base_temperature * (0.75 + 0.5 * position))


def _rollout_temp(base_temperature: float, rollout_idx: int, group_size: int, effort: str = "high") -> float:
    """Deterministic per-rollout temperature spread used when --no-first-token-diversify is active."""
    base = min(base_temperature, 0.7) if effort == "off" else base_temperature
    if group_size <= 1:
        return max(0.01, base)
    position = rollout_idx / float(group_size - 1)
    return max(0.01, round(base * (0.85 + 0.30 * position), 4))


def is_b5_corrupted_record(record: dict[str, Any]) -> tuple[bool, bool]:
    """Check one trajectory record for B5 2-token EOS prefix corruption and double-assistant turns.

    Returns ``(b5_corrupted, has_double_assistant)`` where ``b5_corrupted`` matches
    ``messages[2].role == 'assistant'`` and ``turn_usage[0].completion_tokens <= 2``.
    """
    messages = record.get("messages") or []
    turn_usage = record.get("turn_usage") or []
    b5_corrupted = False
    if (
        isinstance(messages, list)
        and len(messages) > 2
        and isinstance(messages[2], dict)
        and messages[2].get("role") == "assistant"
        and isinstance(turn_usage, list)
        and len(turn_usage) >= 1
        and isinstance(turn_usage[0], dict)
        and "completion_tokens" in turn_usage[0]
        and int(turn_usage[0]["completion_tokens"]) <= 2
    ):
        b5_corrupted = True
    has_double_assistant = isinstance(messages, list) and any(
        isinstance(messages[i], dict)
        and isinstance(messages[i + 1], dict)
        and messages[i].get("role") == "assistant"
        and messages[i + 1].get("role") == "assistant"
        for i in range(len(messages) - 1)
    )
    return b5_corrupted, has_double_assistant


def inspect_b5_trajectories(path: Path) -> dict[str, Any]:
    """Inspect a trajectories.jsonl file for B5 double-assistant / 2-token EOS prefix corruption."""
    total = 0
    b5_corrupted = 0
    double_assistant = 0
    corrupted_samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            is_b5, is_double = is_b5_corrupted_record(rec)
            if is_double:
                double_assistant += 1
            if is_b5:
                b5_corrupted += 1
                usage0 = (rec.get("turn_usage") or [{}])[0]
                corrupted_samples.append({
                    "task_id": rec.get("task_id"),
                    "sample_idx": rec.get("sample_idx", rec.get("rollout_idx")),
                    "completion_tokens_0": int(usage0.get("completion_tokens", 0)),
                    "double_assistant": is_double,
                    "diversify_tokens": int(rec.get("diversify_tokens") or 0),
                })
    return {
        "file": path.name,
        "total": total,
        "b5_corrupted": b5_corrupted,
        "double_assistant": double_assistant,
        "clean": total - b5_corrupted,
        "passed": b5_corrupted == 0,
        "corrupted_samples": corrupted_samples,
    }


def compute_grace_reward(
    effort: str,
    v_exec: int,
    output_tokens: int,
    num_tool_calls: int,
    final_word_count: int,
    bad_schema: bool = False,
    no_final: bool = False,
    loop_detected: bool = False,
) -> float:
    """Compute anti-hacking grace-zone efficiency reward R(x, y, e)."""
    if effort not in GRACE_BOUNDS:
        raise ValueError(f"unknown effort: {effort!r}")
    if loop_detected:
        v_exec = 0
    l_free, l_cap = GRACE_BOUNDS[effort]
    len_pen = min(1.0, max(0.0, (output_tokens - l_free) / float(l_cap - l_free)))
    tool_bonus = max(0.0, 1.0 - (num_tool_calls / float(N_MAX_CALLS)))
    slop_pen = 1.0 if final_word_count > SLOP_WORD_LIMIT else 0.0
    fmt_pen = 1.0 if (bad_schema or no_final or loop_detected) else 0.0
    score = float(v_exec) * (1.0 - LAMBDA_LEN * len_pen + LAMBDA_TOOL * tool_bonus - LAMBDA_SLOP * slop_pen)
    score -= LAMBDA_FMT * fmt_pen
    return round(score, 6)


def detect_tool_loop(call_history: list[str]) -> bool:
    """Detect 3x identical consecutive calls or A-B-A-B repeating cycles."""
    n = len(call_history)
    if n >= 3 and call_history[-1] == call_history[-2] == call_history[-3]:
        return True
    if n >= 4 and call_history[-1] == call_history[-3] and call_history[-2] == call_history[-4] and call_history[-1] != call_history[-2]:
        return True
    return False


def _resolve_safe_path(workspace: Path, rel_path: str) -> Path:
    root = workspace.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"path escapes workspace: {rel_path!r}")
    return target


class SandboxUnavailableError(RuntimeError):
    """Raised when the requested isolation backend cannot be provided (fail closed)."""


# Resource caps for every bwrap command. The sandbox /tmp is RAM-backed, so an unquoted path in a buggy script can
# copy a tree into itself until the host OOMs (this took the dev host down twice); a per-command systemd scope also
# bounds writes to the bind-mounted workspace and forks. Without a user systemd manager only the tmpfs cap applies
# (bwrap >= 0.10 for --size).
SANDBOX_TMPFS_BYTES = 1536 * 1024 * 1024
SANDBOX_MEMORY_MAX = "4G"
SANDBOX_TASKS_MAX = 512
_SCOPE_BUS_ENV = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")  # systemd-run needs these; the sandbox does not
_SCOPE_PREFIX: list[str] | None = None
_TMPFS_ARGS: list[str] | None = None


def _tmpfs_args() -> list[str]:
    """`--size N --tmpfs /tmp` when this bwrap supports --size (0.10+), else an uncapped `--tmpfs /tmp`."""
    global _TMPFS_ARGS
    if _TMPFS_ARGS is None:
        try:
            help_text = subprocess.run(["bwrap", "--help"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            help_text = ""
        size = ["--size", str(SANDBOX_TMPFS_BYTES)] if "--size" in help_text else []
        _TMPFS_ARGS = size + ["--tmpfs", "/tmp"]
    return _TMPFS_ARGS


def _scope_bus_env() -> dict[str, str]:
    return {k: os.environ[k] for k in _SCOPE_BUS_ENV if os.environ.get(k)}


def _scope_prefix() -> list[str]:
    """`systemd-run --user --scope` with MemoryMax/TasksMax if it works here, else [] (probed once).

    The bus variables reach systemd-run only: `env -u` drops them again before bwrap starts.
    """
    global _SCOPE_PREFIX
    if _SCOPE_PREFIX is None:
        prefix = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                  "-p", f"MemoryMax={SANDBOX_MEMORY_MAX}", "-p", "MemorySwapMax=0",
                  "-p", f"TasksMax={SANDBOX_TASKS_MAX}", "--", "env"]
        for k in _SCOPE_BUS_ENV:
            prefix += ["-u", k]
        ok = False
        if shutil.which("systemd-run"):
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", **_scope_bus_env()}
            try:
                ok = subprocess.run(prefix + ["true"], env=env, capture_output=True, timeout=20).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        _SCOPE_PREFIX = prefix if ok else []
    return _SCOPE_PREFIX


class SandboxExecutor:
    """Execute canonical actions inside an isolated workspace (bwrap / docker).

    Fails closed: if the requested isolation is unavailable it raises instead of running
    model-generated commands on the host. The unisolated ``subprocess`` backend is only
    allowed with ``allow_host=True`` (explicit trusted fixtures, e.g. self-tests).
    """

    def __init__(
        self,
        workspace: Path,
        backend: str = "auto",
        timeout_s: int = 30,
        docker_image: str = "",
        allow_host: bool = False,
    ):
        self.workspace = workspace.resolve()
        self.timeout_s = timeout_s
        self.docker_image = docker_image
        if backend == "auto":
            if shutil.which("bwrap"):
                backend = "bwrap"
            elif docker_image and shutil.which("docker"):
                backend = "docker"
            else:
                raise SandboxUnavailableError(
                    "no isolation backend available (install bubblewrap, or pass --docker-image with docker)"
                )
        if backend == "bwrap" and not shutil.which("bwrap"):
            raise SandboxUnavailableError("sandbox backend 'bwrap' requested but bwrap is not installed")
        if backend == "docker":
            if not docker_image:
                raise SandboxUnavailableError("sandbox backend 'docker' requires a configured --docker-image")
            if not shutil.which("docker"):
                raise SandboxUnavailableError("sandbox backend 'docker' requested but docker is not installed")
        if backend == "subprocess" and not allow_host:
            raise SandboxUnavailableError(
                "sandbox backend 'subprocess' runs on the host; pass --trusted-local-fixtures to allow it"
            )
        if backend not in ("bwrap", "docker", "subprocess"):
            raise SandboxUnavailableError(f"unknown sandbox backend {backend!r}")
        self.backend = backend

    def _run_shell(self, command: str, timeout: int | None = None, workdir: str | None = None) -> tuple[int, str]:
        eff_timeout = max(1, min(self.timeout_s, int(timeout))) if timeout else self.timeout_s
        cwd = self.workspace if not workdir else _resolve_safe_path(self.workspace, workdir)
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/tmp",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        rel_cwd = cwd.relative_to(self.workspace).as_posix() if cwd != self.workspace else ""
        inner_cwd = "/workspace" + (f"/{rel_cwd}" if rel_cwd else "")
        if self.backend == "bwrap":
            cmd = _scope_prefix() + [
                "bwrap",
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/lib", "/lib",
                "--ro-bind", "/bin", "/bin",
                "--symlink", "usr/lib64", "/lib64",
                # /usr/bin/cc and friends resolve through update-alternatives symlinks.
                "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                "--proc", "/proc",
                "--dev", "/dev",
                *_tmpfs_args(),
                "--bind", str(self.workspace), "/workspace",
                "--chdir", inner_cwd,
                "--unshare-net",
                "--unshare-pid",  # a timeout kills the whole sandbox, not just bwrap (no orphans on the host)
                "--die-with-parent",
                "bash", "-lc", command,
            ]
        elif self.backend == "docker":
            cmd = [
                "docker", "run", "--rm", "--network=none",
                "--memory=2g", "--cpus=2",
                "-v", f"{self.workspace}:/workspace",
                "-w", inner_cwd,
                self.docker_image,
                "bash", "-lc", command,
            ]
        else:
            cmd = ["bash", "-lc", command]  # trusted fixtures only (allow_host=True)
        try:
            run_env = dict(clean_env, **_scope_bus_env()) if cmd[0] == "systemd-run" else clean_env
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=run_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return proc.returncode, out[:16384]
        except subprocess.TimeoutExpired:
            return 124, f"[timeout after {eff_timeout}s]"

    def execute(self, action: dict[str, Any]) -> tuple[int, str]:
        op = action["op"]
        try:
            if op == "read":
                path = _resolve_safe_path(self.workspace, action["path"])
                if not path.is_file():
                    return 1, f"error: file not found: {action['path']}"
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                offset = max(1, int(action.get("offset") or 1))
                limit = int(action["limit"]) if action.get("limit") else len(lines)
                slice_lines = lines[offset - 1: offset - 1 + max(0, limit)]
                return 0, "\n".join(slice_lines)[:16384]
            if op == "write":
                path = _resolve_safe_path(self.workspace, action["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(action["content"], encoding="utf-8")
                return 0, f"wrote {len(action['content'])} bytes to {action['path']}"
            if op == "edit":
                path = _resolve_safe_path(self.workspace, action["path"])
                if not path.is_file():
                    return 1, f"error: file not found: {action['path']}"
                text = path.read_text(encoding="utf-8")
                replace_all = bool(action.get("replace_all", False))
                for item in action["edits"]:
                    old, new = item["old"], item["new"]
                    if old not in text:
                        return 1, f"error: target text not found in {action['path']}"
                    text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
                path.write_text(text, encoding="utf-8")
                return 0, f"edited {action['path']} ({len(action['edits'])} hunk(s))"
            if op == "delete":
                path = _resolve_safe_path(self.workspace, action["path"])
                if path.is_file():
                    path.unlink()
                    return 0, f"deleted {action['path']}"
                return 1, f"error: file not found: {action['path']}"
            if op == "bash":
                return self._run_shell(action["command"], action.get("timeout"), action.get("workdir"))
            return 1, f"error: unsupported op {op!r}"
        except (OSError, ValueError) as exc:
            return 1, f"error: {exc}"


def _chat_completion_sync(
    base_url: str,
    payload: dict[str, Any],
    api_key: str,
    timeout_s: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_think_and_content(msg: dict[str, Any]) -> tuple[str, str]:
    reasoning = str(msg.get("reasoning_content") or "")
    content = str(msg.get("content") or "")
    if not reasoning and "<think>" in content and "</think>" in content:
        start = content.index("<think>") + len("<think>")
        end = content.index("</think>")
        reasoning = content[start:end].strip()
        content = content[end + len("</think>"):].strip()
    return reasoning, content


def _make_dry_run_trajectory(
    task: dict[str, Any],
    sample_idx: int,
    rng: random.Random,
    group_size: int = 1,
    first_token_diversify: bool = False,
    diversify_tokens: int = 2,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Synthesize a deterministic realistic trajectory for --dry-run / --self-test."""
    harness = task["harness"]
    effort = task["effort"]
    l_free, l_cap = GRACE_BOUNDS[effort]
    # Produce a guaranteed contrastive mix across samples so DAPO filtering retains groups.
    passed = sample_idx in (0, 1, 2, 3) if task["max_turns"] > 1 else sample_idx % 2 == 0
    bloated = passed and sample_idx in (2, 3)
    loop_detected = (not passed) and sample_idx == 5 and harness != "plain"
    bad_schema = (not passed) and sample_idx == 4 and harness != "plain" and (rng.random() < 0.25)

    out_tokens = (
        int(l_free * 0.65) + rng.randint(50, 200)
        if passed and not bloated
        else int(l_free + 0.75 * (l_cap - l_free))
    )
    n_calls = 0 if harness == "plain" else (3 if passed and not bloated else (8 if bloated else 10))
    final_words = 45 if (passed and not bloated) else 310
    think_text = (
        ""
        if effort == "off"
        else f"Inspecting {task['task_id']} under effort={effort} ({harness}); plan minimal verified fix."
    )
    messages = build_messages(harness, task["prompt"], effort=effort)
    tool_calls_log: list[dict[str, Any]] = []
    if harness != "plain":
        action = {"op": "bash", "command": "echo dry-run-check"}
        call = convert_canonical_to_harness_call(harness, action)
        check = normalize_tool_call(harness, call["name"], call["arguments"])
        assert check["valid"] and not check["pi_leak"], check
        tool_calls_log.append(call)
        messages.append({
            "role": "assistant",
            "reasoning_content": think_text,
            "content": "Running check.",
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": "call_0",
            "content": "dry-run-check\n",
        })

    final_content = (
        ""
        if bad_schema
        else "Completed dry-run verification."
    )
    messages.append({
        "role": "assistant",
        "reasoning_content": think_text,
        "content": final_content,
    })

    reward = compute_grace_reward(
        effort=effort,
        v_exec=1 if passed else 0,
        output_tokens=out_tokens,
        num_tool_calls=n_calls,
        final_word_count=final_words,
        bad_schema=bad_schema,
        no_final=not bool(final_content),
        loop_detected=loop_detected,
    )
    return {
        "task_id": task["task_id"],
        "source": task["source"],
        "canary": bool(task.get("canary")),
        "harness": harness,
        "task_prompt": task["prompt"],
        "reference_fix": task.get("reference_fix") if task.get("reference_fix_verified") is True else None,
        "reference_fix_verified": task.get("reference_fix_verified") is True,
        "effort": effort,
        "tools": get_tool_schemas(harness),
        "sample_idx": sample_idx,
        "rollout_idx": sample_idx,
        "diversify_tokens": diversify_tokens if first_token_diversify and group_size > 1 else 0,
        "first_token_temp": (
            _first_token_temp(temperature, sample_idx, group_size)
            if first_token_diversify and group_size > 1
            else _rollout_temp(temperature, sample_idx, group_size, effort)
        ),
        "rollout_temp": (
            temperature if (first_token_diversify and group_size > 1)
            else _rollout_temp(temperature, sample_idx, group_size, effort)
        ),
        "v_exec": 1 if passed else 0,
        "reward": reward,
        "output_tokens": out_tokens,
        "reasoning_tokens": 0 if effort == "off" else max(1, out_tokens // 3),
        "num_tool_calls": n_calls,
        "final_word_count": final_words,
        "bad_schema": bad_schema,
        "pi_leak": False,
        "loop_detected": loop_detected,
        "messages": messages,
    }


def hydrated_task_dir(task: dict[str, Any], hydrated_root: Path | None) -> Path | None:
    if hydrated_root is None:
        return None
    d = hydrated_root / task["task_id"]
    return d if d.is_dir() else None


def resolve_verifier(task: dict[str, Any], hydrated_root: Path | None) -> str:
    """Return the hidden verification command for a hydrated task, or '' when there is none."""
    cmd = str(task.get("verify_cmd") or "").strip()
    if cmd:
        return cmd
    d = hydrated_task_dir(task, hydrated_root)
    if d is not None and (d / "verify.sh").is_file():
        return "bash /verify/verify.sh"
    return ""


def check_live_tasks(tasks: list[dict[str, Any]], hydrated_root: Path | None) -> list[str]:
    """Pre-flight for live mode: every task needs a hydrated workspace and a verifier."""
    problems: list[str] = []
    for task in tasks:
        tid = task["task_id"]
        d = hydrated_task_dir(task, hydrated_root)
        if d is None or not (d / "workspace").is_dir():
            problems.append(f"{tid}: no hydrated workspace (expected <hydrated-root>/{tid}/workspace)")
            continue
        if not resolve_verifier(task, hydrated_root):
            problems.append(f"{tid}: no verifier (verify_cmd in manifest or <hydrated-root>/{tid}/verify.sh)")
    return problems


def _hydrate_workspace(task: dict[str, Any], hydrated_root: Path | None, workspace: Path) -> None:
    d = hydrated_task_dir(task, hydrated_root)
    if d is None:
        raise FileNotFoundError(f"{task['task_id']}: task is not hydrated")
    shutil.copytree(d / "workspace", workspace, dirs_exist_ok=True)
    if (d / "verify.sh").is_file():
        # Hidden verifier lives outside the agent-visible tree until verification time.
        vdir = workspace.parent / "verify"
        vdir.mkdir(exist_ok=True)
        if (d / "verify").is_dir():
            # Hidden test files that verify.sh reads from its own directory.
            shutil.copytree(d / "verify", vdir, dirs_exist_ok=True)
        shutil.copy2(d / "verify.sh", vdir / "verify.sh")


async def run_live_rollout(
    task: dict[str, Any],
    sample_idx: int,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    sandbox_backend: str,
    semaphore: asyncio.Semaphore,
    hydrated_root: Path | None = None,
    docker_image: str = "",
    allow_host: bool = False,
    group_size: int = 1,
    first_token_diversify: bool = False,
    diversify_tokens: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one multi-turn on-policy rollout against a live `extensa serve` instance."""
    harness = task["harness"]
    effort = task["effort"]
    tools = get_tool_schemas(harness)
    messages = build_messages(harness, task["prompt"], effort=effort)
    if not 1 <= diversify_tokens <= 2:
        raise ValueError("diversify_tokens must be 1 or 2 (only token positions 0..1 are eligible)")
    diversify = first_token_diversify and group_size > 1
    rollout_temp = (
        (temperature if effort != "off" else min(temperature, 0.7))
        if diversify
        else _rollout_temp(temperature, sample_idx, group_size, effort)
    )
    first_temp = _first_token_temp(temperature, sample_idx, group_size) if diversify else rollout_temp
    call_sigs: list[str] = []
    bad_schema = False
    pi_leak = False
    loop_detected = False
    out_tokens = 0
    reasoning_tokens = 0
    final_content = ""
    num_tool_calls = 0
    turn_usage: list[dict[str, int]] = []
    verification_diagnostic = ""

    verify_cmd = resolve_verifier(task, hydrated_root)
    if not verify_cmd:
        raise ValueError(f"{task['task_id']}: refusing live rollout without a verifier")
    with tempfile.TemporaryDirectory(prefix="extensa_v05_") as td:
        workspace = Path(td) / "workspace"
        workspace.mkdir()
        _hydrate_workspace(task, hydrated_root, workspace)
        backend = sandbox_backend
        if backend == "auto" and task.get("backend") == "docker" and (task.get("docker_image") or docker_image):
            backend = "docker"
        executor = SandboxExecutor(
            workspace,
            backend=backend,
            timeout_s=int(task.get("verify_timeout_s", 30)),
            docker_image=str(task.get("docker_image") or docker_image),
            allow_host=allow_host,
        )
        async def _call_llm(payload: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                return await asyncio.to_thread(_chat_completion_sync, base_url, payload, api_key)

        if diversify:
            # The server has no per-token sampling controls. Generate only the eligible
            # prefix here, then condition the ordinary-temperature rollout on it.
            prefix_payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": first_temp,
                "top_p": top_p,
                "max_tokens": diversify_tokens,
                "reasoning_effort": effort,
                "preserve_thinking": True,
                "seed": seed + sample_idx * 1009,
            }
            if tools:
                prefix_payload["tools"] = tools
            prefix_resp = await _call_llm(prefix_payload)
            prefix_usage = prefix_resp.get("usage") or {}
            turn_usage.append({
                "prompt_tokens": int(prefix_usage.get("prompt_tokens") or 0),
                "completion_tokens": int(prefix_usage.get("completion_tokens") or 0),
                "cached_tokens": int((prefix_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            })
            out_tokens += int(prefix_usage.get("completion_tokens") or 0)
            reasoning_tokens += int(
                (prefix_usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            )
            prefix_msg = ((prefix_resp.get("choices") or [{}])[0].get("message") or {})
            prefix_reasoning, prefix_content = _extract_think_and_content(prefix_msg)
            prefix_entry: dict[str, Any] = {"role": "assistant", "content": prefix_content}
            if prefix_reasoning:
                prefix_entry["reasoning_content"] = prefix_reasoning
            if prefix_msg.get("tool_calls"):
                prefix_entry["tool_calls"] = prefix_msg["tool_calls"]
            if prefix_content or prefix_reasoning or prefix_msg.get("tool_calls"):
                messages.append(prefix_entry)

        for _turn in range(int(task.get("max_turns", 16))):
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": rollout_temp,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "reasoning_effort": effort,
                "preserve_thinking": True,
                "seed": seed + sample_idx * 1009 + _turn + 1,
            }
            if tools:
                payload["tools"] = tools
            resp = await _call_llm(payload)
            usage = resp.get("usage") or {}
            # Per-request token counts: Gate 0 checks the trainer's rendering against prompt_tokens.
            turn_usage.append({"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                               "completion_tokens": int(usage.get("completion_tokens") or 0),
                               "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)})
            out_tokens += int(usage.get("completion_tokens") or 0)
            reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            reasoning, content = _extract_think_and_content(msg)
            tcalls = msg.get("tool_calls") or []
            # Thinking lives only in reasoning_content: the chat template renders it, so repeating it
            # inside content would render it twice (and train on a sequence the server never saw).
            assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                assistant_entry["reasoning_content"] = reasoning
            if tcalls:
                assistant_entry["tool_calls"] = tcalls
            messages.append(assistant_entry)

            if not tcalls:
                final_content = content
                break

            for tc in tcalls:
                num_tool_calls += 1
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                sig = f"{tname}:{raw_args}"
                call_sigs.append(sig)
                if detect_tool_loop(call_sigs):
                    loop_detected = True
                norm = normalize_tool_call(harness, tname, raw_args)
                if norm["pi_leak"]:
                    pi_leak = True
                if not norm["valid"]:
                    bad_schema = True
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{num_tool_calls}"),
                        "content": f"schema error: {norm['error']}",
                    })
                    continue
                outputs = []
                for act in norm["actions"]:
                    rc, out = await asyncio.to_thread(executor.execute, act)
                    outputs.append(f"[exit={rc}]\n{out}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{num_tool_calls}"),
                    "content": "\n---\n".join(outputs)[:16384],
                })
            if loop_detected:
                break

        # Post-hoc verification (hidden test command). The verifier is mounted only now.
        verified = False
        if loop_detected:
            v_exec = 0
        else:
            # Single-turn answers (anchors, plain harness) are checked from this file.
            # Remove anything the agent planted at these paths first (a symlink would redirect host writes).
            for planted in (workspace / ".final_answer.txt", workspace / ".verify"):
                if planted.is_symlink() or planted.is_file():
                    planted.unlink()
                elif planted.is_dir():
                    shutil.rmtree(planted)
            (workspace / ".final_answer.txt").write_text(final_content, encoding="utf-8")
            vsrc = workspace.parent / "verify"
            if vsrc.is_dir():
                shutil.copytree(vsrc, workspace / ".verify", dirs_exist_ok=True)
                inner = f"{workspace}/.verify/" if executor.backend == "subprocess" else "/workspace/.verify/"
                verify_cmd = verify_cmd.replace("/verify/", inner)
            nonce = secrets.token_hex(16)
            uses_wrapper = verify_cmd.strip().endswith(".verify/verify.sh")
            cmd = f"VERIFY_NONCE={nonce} {verify_cmd}" if uses_wrapper else verify_cmd
            rc, vout = await asyncio.to_thread(executor.execute, {"op": "bash", "command": cmd})
            verification_diagnostic = sanitize_diagnostic(vout)
            # Hydrated verifiers must also echo this run's nonce, proving they reached their final check.
            v_exec = 1 if rc == 0 and (not uses_wrapper or f"VERIFIED {nonce}" in vout) else 0
            verified = True

    final_words = len(final_content.split())
    reward = compute_grace_reward(
        effort=effort,
        v_exec=v_exec,
        output_tokens=out_tokens,
        num_tool_calls=num_tool_calls,
        final_word_count=final_words,
        bad_schema=(bad_schema or pi_leak),
        no_final=not bool(final_content.strip()),
        loop_detected=loop_detected,
    )
    return {
        "task_id": task["task_id"],
        "source": task["source"],
        "canary": bool(task.get("canary")),
        "harness": harness,
        "task_prompt": task["prompt"],
        "reference_fix": task.get("reference_fix") if task.get("reference_fix_verified") is True else None,
        "reference_fix_verified": task.get("reference_fix_verified") is True,
        "effort": effort,
        "tools": tools,
        "turn_usage": turn_usage,
        "sample_idx": sample_idx,
        "rollout_idx": sample_idx,
        "diversify_tokens": diversify_tokens if diversify else 0,
        "first_token_temp": first_temp,
        "rollout_temp": rollout_temp,
        "v_exec": v_exec,
        "verified": verified,
        "sandbox": executor.backend,
        "reward": reward,
        "output_tokens": out_tokens,
        "reasoning_tokens": reasoning_tokens,
        "num_tool_calls": num_tool_calls,
        "final_word_count": final_words,
        "bad_schema": bad_schema,
        "pi_leak": pi_leak,
        "loop_detected": loop_detected,
        "verification_diagnostic": verification_diagnostic,
        "messages": messages,
    }


def _is_anchor_group(trajs: list[dict[str, Any]]) -> bool:
    first = trajs[0]
    return first.get("source") == "code_math_anchor" or first.get("harness") == "plain"


def _stratify_moderate_first(
    items: list[tuple[str, list[dict[str, Any]]]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Order groups moderate-difficulty first, round-robin stratified by (harness, effort)."""
    bands: dict[int, dict[tuple[str, str], list[tuple[float, str, list[dict[str, Any]]]]]] = {
        0: {},
        1: {},
        2: {},
    }
    for tid, trajs in items:
        pass_rate = sum(int(t.get("v_exec", 0) == 1) for t in trajs) / float(max(1, len(trajs)))
        dist = round(abs(pass_rate - 0.5), 6)
        band = 0 if dist <= 0.20 else (1 if dist < 0.5 else 2)
        key = (str(trajs[0].get("harness") or ""), str(trajs[0].get("effort") or ""))
        bands[band].setdefault(key, []).append((dist, tid, trajs))

    ordered: list[tuple[str, list[dict[str, Any]]]] = []
    for band in (0, 1, 2):
        buckets = bands[band]
        if not buckets:
            continue
        sorted_keys = sorted(buckets.keys())
        queues = {
            k: [(tid, trajs) for _dist, tid, trajs in sorted(buckets[k], key=lambda x: (x[0], x[1]))]
            for k in sorted_keys
        }
        idx = 0
        while any(queues[k] for k in sorted_keys):
            for k in sorted_keys:
                if idx < len(queues[k]):
                    ordered.append(queues[k][idx])
            idx += 1
            if all(idx >= len(queues[k]) for k in sorted_keys):
                break
    return ordered


def order_task_groups(
    groups_raw: dict[str, list[dict[str, Any]]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Uniformly interleave anchor groups across coding groups (moderate difficulty first, stratified)."""
    coding_raw: list[tuple[str, list[dict[str, Any]]]] = []
    anchor_raw: list[tuple[str, list[dict[str, Any]]]] = []
    for tid, trajs in groups_raw.items():
        if not trajs:
            continue
        if _is_anchor_group(trajs):
            anchor_raw.append((tid, trajs))
        else:
            coding_raw.append((tid, trajs))

    coding = _stratify_moderate_first(coding_raw)
    anchors = _stratify_moderate_first(anchor_raw)
    if not anchors:
        return coding
    if not coding:
        return anchors

    # Balanced uniform spacing: place each minor item at evenly spaced slots in the major stream.
    if len(coding) >= len(anchors):
        major, minor = coding, anchors
    else:
        major, minor = anchors, coding
    n_major = len(major)
    n_minor = len(minor)
    slots: dict[int, list[tuple[str, list[dict[str, Any]]]]] = {}
    for k, item in enumerate(minor):
        pos = round((k + 1) * n_major / float(n_minor + 1))
        pos = max(0, min(n_major, pos))
        slots.setdefault(pos, []).append(item)

    interleaved: list[tuple[str, list[dict[str, Any]]]] = []
    for i, item in enumerate(major):
        if i in slots:
            interleaved.extend(slots[i])
        interleaved.append(item)
    if n_major in slots:
        interleaved.extend(slots[n_major])
    return interleaved


def build_training_records(
    groups_raw: dict[str, list[dict[str, Any]]],
    min_std: float = DAPO_MIN_STD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert raw rollout groups into filtered GRPO groups and DPO preference pairs."""
    grpo_groups: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []

    for tid, trajs in order_task_groups(groups_raw):
        if len(trajs) < 2:
            continue
        rewards = [float(t["reward"]) for t in trajs]
        std_r = statistics.pstdev(rewards)
        if std_r < min_std:
            continue
        mean_r = sum(rewards) / len(rewards)
        annotated = []
        for t in trajs:
            adv = max(-1.5, min(1.5, float(t["reward"]) - mean_r))
            item = dict(t)
            item["advantage"] = round(adv, 6)
            annotated.append(item)

        grpo_groups.append({
            "task_id": tid,
            "source": trajs[0]["source"],
            "harness": trajs[0]["harness"],
            "effort": trajs[0]["effort"],
            "tools": trajs[0].get("tools") or [],
            "mean_reward": round(mean_r, 6),
            "std_reward": round(std_r, 6),
            "trajectories": annotated,
        })

        # DPO pairs: highest-reward passing rollout paired with up to 2 losers:
        # prefer pass-vs-fail (70%) and concise-pass-vs-bloated-pass (30%, margin >= 0.08).
        passes = sorted([t for t in trajs if t["v_exec"] == 1], key=lambda x: x["reward"], reverse=True)
        fails = sorted([t for t in trajs if t["v_exec"] == 0], key=lambda x: x["reward"])
        if not passes:
            continue
        winner = passes[0]
        chosen_losers: list[tuple[str, dict[str, Any]]] = []
        if fails:
            chosen_losers.append(("pass_vs_fail", fails[0]))
        bloated_passes = [p for p in passes[1:] if (winner["reward"] - p["reward"]) >= DPO_CONCISE_MARGIN]
        if bloated_passes:
            chosen_losers.append(("concise_vs_bloated", bloated_passes[-1]))
        elif len(fails) > 1:
            chosen_losers.append(("pass_vs_fail", fails[1]))

        for pair_kind, loser in chosen_losers[:2]:
            dpo_pairs.append({
                "task_id": tid,
                "source": winner["source"],
                "harness": winner["harness"],
                "effort": winner["effort"],
                "tools": winner.get("tools") or [],
                "pair_kind": pair_kind,
                "reward_margin": round(float(winner["reward"]) - float(loser["reward"]), 6),
                "chosen": winner["messages"],
                "rejected": loser["messages"],
                "chosen_reward": winner["reward"],
                "rejected_reward": loser["reward"],
                "chosen_tokens": winner["output_tokens"],
                "rejected_tokens": loser["output_tokens"],
            })

    return grpo_groups, dpo_pairs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    task_start = int(getattr(args, "task_start", 0) or 0)
    task_end = int(getattr(args, "task_end", 0) or 0)
    if task_start > 0 or task_end > 0:
        tasks = tasks[task_start : (task_end if task_end > 0 else None)]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    t0 = time.monotonic()
    groups_raw: dict[str, list[dict[str, Any]]] = {}
    reflection_records: list[dict[str, Any]] = []
    first_token_diversify = bool(getattr(args, "first_token_diversify", False))
    diversify_tokens = int(getattr(args, "diversify_tokens", 2))
    adaptive_group = bool(getattr(args, "adaptive_group", False))
    group_by_task = bool(getattr(args, "group_by_task", True))
    if not 1 <= diversify_tokens <= 2:
        raise ValueError("--diversify-tokens must be 1 or 2")
    if args.dry_run:
        rng = random.Random(args.seed)
        for task in tasks:
            groups_raw[task["task_id"]] = [
                _make_dry_run_trajectory(
                    task, s, rng, args.group_size, first_token_diversify,
                    diversify_tokens, args.temperature,
                )
                for s in range(args.group_size)
            ]
        reflection_records = [traj for trajectories in groups_raw.values() for traj in trajectories]
    else:
        hydrated_root = getattr(args, "hydrated_root", None)
        problems = check_live_tasks(tasks, hydrated_root)
        if problems:
            head = "\n  ".join(problems[:10])
            raise SystemExit(
                f"live rollouts refused: {len(problems)}/{len(tasks)} task(s) are not runnable:\n  {head}"
                + ("\n  ..." if len(problems) > 10 else "")
            )
        # Probe the isolation backend once before sending any request (fail closed).
        with tempfile.TemporaryDirectory(prefix="extensa_v05_probe_") as probe:
            SandboxExecutor(Path(probe), backend=args.sandbox, docker_image=getattr(args, "docker_image", ""),
                            allow_host=getattr(args, "trusted_local_fixtures", False))
        # Semaphore guards single-stream GPU inference calls while bwrap sandboxes overlap on CPU.
        sem = asyncio.Semaphore(max(1, args.concurrency))
        out_dir_live = Path(args.out_dir)
        out_dir_live.mkdir(parents=True, exist_ok=True)
        traj_path = out_dir_live / "trajectories.jsonl"
        progress_path = out_dir_live / "progress.json"
        eff_max_group = min(args.group_size, 4) if adaptive_group else args.group_size
        total = len(tasks) * eff_max_group
        done = {"n": 0, "pass": 0, "errors": 0, "tasks_done": 0, "stopped_early_2": 0}

        async def logged(coro: Any, task: dict[str, Any], s_idx: int, g_size: int) -> dict[str, Any]:
            tid = task["task_id"]
            # Append every finished rollout so a long run is observable and survives a crash.
            try:
                traj = await coro
            except Exception as exc:  # noqa: BLE001 - one failed request must not sink the batch
                traj = {
                    "task_id": tid, "sample_idx": s_idx, "rollout_idx": s_idx,
                    "source": task.get("source"), "harness": task.get("harness"),
                    "effort": task.get("effort"), "task_prompt": task.get("prompt"),
                    "diversify_tokens": diversify_tokens if first_token_diversify and g_size > 1 else 0,
                    "first_token_temp": (
                        _first_token_temp(args.temperature, s_idx, g_size)
                        if first_token_diversify and g_size > 1 else args.temperature
                    ),
                    "canary": bool(task.get("canary")), "error": sanitize_diagnostic(
                        f"{type(exc).__name__}: {exc}"
                    ), "v_exec": 0, "verified": False, "reward": 0.0, "messages": [],
                }
                done["errors"] += 1
            with traj_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(traj, ensure_ascii=False) + "\n")
            done["n"] += 1
            done["pass"] += int(traj.get("v_exec") == 1)
            if traj.get("canary") and traj.get("v_exec") == 1:
                (out_dir_live / "CANARY_ALERT.json").write_text(json.dumps(
                    {"task_id": tid, "sample_idx": s_idx, "completed": done["n"]}) + "\n", encoding="utf-8")
                raise SystemExit(f"HALT: impossible canary {tid}#{s_idx} passed verification; the verifier was bypassed. "
                                 f"See {traj_path} and CANARY_ALERT.json.")
            progress_path.write_text(json.dumps({
                "completed": done["n"], "max_total": total, "tasks_done": done["tasks_done"],
                "tasks_total": len(tasks), "passed": done["pass"], "errors": done["errors"],
                "stopped_early_2": done["stopped_early_2"],
                "elapsed_s": round(time.monotonic() - t0, 1)}) + "\n", encoding="utf-8")
            print(f"[rollout] {done['n']}/{total} (task {done['tasks_done']}/{len(tasks)}) {tid}#{s_idx} "
                  f"v_exec={traj.get('v_exec')} tok={traj.get('output_tokens', 0)} calls={traj.get('num_tool_calls', 0)}"
                  + (f" error={traj['error']}" if "error" in traj else ""), file=sys.stderr, flush=True)
            return traj

        def _make_attempt(task: dict[str, Any], s: int, g_size: int) -> Any:
            return logged(
                run_live_rollout(
                    task=task,
                    sample_idx=s,
                    base_url=args.base_url,
                    model=args.model,
                    api_key=args.api_key,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    sandbox_backend=args.sandbox,
                    semaphore=sem,
                    hydrated_root=hydrated_root,
                    docker_image=getattr(args, "docker_image", ""),
                    allow_host=getattr(args, "trusted_local_fixtures", False),
                    group_size=g_size,
                    first_token_diversify=first_token_diversify,
                    diversify_tokens=diversify_tokens,
                    seed=args.seed,
                ),
                task,
                s,
                g_size,
            )

        results: list[dict[str, Any]] = []
        if group_by_task or adaptive_group:
            # Keep 1 task active at a time so Extensa's KV prefix cache stays hot across attempts,
            # while overlapping attempts' CPU bwrap execution with single-stream GPU inference.
            for task in tasks:
                tid = task["task_id"]
                if adaptive_group:
                    wave1_n = min(2, eff_max_group)
                    wave1 = list(await asyncio.gather(*[_make_attempt(task, s, eff_max_group) for s in range(wave1_n)]))
                    task_trajs = list(wave1)
                    passes_w1 = sum(1 for t in wave1 if t.get("v_exec") == 1)
                    is_canary = bool(task.get("canary"))
                    # Stop at 2 if trivial 2/2 pass (OPSD still uses it) or canary already verified 0/2.
                    if (passes_w1 == wave1_n and wave1_n >= 2) or is_canary:
                        done["stopped_early_2"] += 1
                    elif eff_max_group > wave1_n:
                        wave2 = list(await asyncio.gather(
                            *[_make_attempt(task, s, eff_max_group) for s in range(wave1_n, eff_max_group)]
                        ))
                        task_trajs.extend(wave2)
                else:
                    task_trajs = list(await asyncio.gather(
                        *[_make_attempt(task, s, args.group_size) for s in range(args.group_size)]
                    ))
                done["tasks_done"] += 1
                results.extend(task_trajs)
                for traj in task_trajs:
                    if "error" not in traj and not traj.get("canary"):
                        groups_raw.setdefault(tid, []).append(traj)
            progress_path.write_text(json.dumps({
                "completed": done["n"], "max_total": total, "tasks_done": done["tasks_done"],
                "tasks_total": len(tasks), "passed": done["pass"], "errors": done["errors"],
                "stopped_early_2": done["stopped_early_2"],
                "elapsed_s": round(time.monotonic() - t0, 1)}) + "\n", encoding="utf-8")
        else:
            coros = []
            meta = []
            for task in tasks:
                for s in range(args.group_size):
                    meta.append(task["task_id"])
                    coros.append(_make_attempt(task, s, args.group_size))
            results = list(await asyncio.gather(*coros))
            for tid, traj in zip(meta, results):
                if "error" not in traj and not traj.get("canary"):
                    groups_raw.setdefault(tid, []).append(traj)
        reflection_records = results

    hydrated_root = getattr(args, "hydrated_root", None)
    grpo_groups, dpo_pairs = build_training_records(groups_raw, min_std=DAPO_MIN_STD)
    out_dir = Path(args.out_dir)
    grpo_path = out_dir / "grpo_groups.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    write_jsonl(grpo_path, grpo_groups)
    write_jsonl(dpo_path, dpo_pairs)
    reflection_out = getattr(args, "reflection_out", None)
    opsd_out = getattr(args, "opsd_out", None)
    emit_ref = bool(getattr(args, "emit_reflections", False) or reflection_out)
    reflection_path = Path(reflection_out) if reflection_out else out_dir / "reflections.jsonl"
    opsd_path = (
        Path(opsd_out)
        if opsd_out
        else (reflection_path.parent / "opsd_reflections.jsonl" if reflection_out else out_dir / "opsd_reflections.jsonl")
    )
    reflections: list[dict[str, Any]] = []
    if emit_ref:
        reflections = build_reflection_traces(reflection_records, hydrated_root=hydrated_root)
        write_jsonl(reflection_path, reflections)
    opsd_reflections = build_opsd_reflections(reflection_records, hydrated_root=hydrated_root)
    write_jsonl(opsd_path, opsd_reflections)

    elapsed = round(time.monotonic() - t0, 3)
    return {
        "mode": "dry_run" if args.dry_run else "live",
        "tasks_processed": len(tasks),
        "group_size": args.group_size,
        "temperature": args.temperature,
        "first_token_diversify": first_token_diversify,
        "diversify_tokens": diversify_tokens,
        "grpo_groups_kept": len(grpo_groups),
        "dpo_pairs_built": len(dpo_pairs),
        "grpo_path": str(grpo_path),
        "dpo_path": str(dpo_path),
        "reflection_path": str(reflection_path) if emit_ref else "",
        "reflection_traces": len(reflections) if emit_ref else 0,
        "opsd_reflection_path": str(opsd_path),
        "opsd_reflection_traces": len(opsd_reflections),
        "elapsed_s": elapsed,
    }


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Verify loop detector
        assert detect_tool_loop(["a", "a", "a"])
        assert detect_tool_loop(["a", "b", "a", "b"])
        assert not detect_tool_loop(["a", "b", "c", "a"])
        # Verify grace-zone reward bounds
        r_short = compute_grace_reward("low", 1, 1500, 3, 50)
        r_bloat = compute_grace_reward("low", 1, 9500, 18, 300)
        r_fail = compute_grace_reward("low", 0, 500, 2, 20, bad_schema=True)
        assert r_short > r_bloat > 0.0 > r_fail, (r_short, r_bloat, r_fail)

        manifest_path = HERE / "envs" / "manifest.json"
        if not manifest_path.is_file():
            from prepare_tasks import build_manifest
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(build_manifest()), encoding="utf-8")

        args = argparse.Namespace(
            manifest=manifest_path,
            out_dir=str(tmp / "out"),
            dry_run=True,
            limit=8,
            group_size=6,
            concurrency=4,
            temperature=0.7,
            top_p=0.95,
            max_tokens=4096,
            sandbox="subprocess",
            base_url="http://127.0.0.1:8080",
            model="Qwen/Qwen4-35B-A3B",
            api_key="",
            seed=42,
            first_token_diversify=False,
            diversify_tokens=2,
            emit_reflections=True,
            reflection_out=None,
            opsd_out=None,
        )
        summary = asyncio.run(run_pipeline(args))
        assert summary["grpo_groups_kept"] == 8, summary
        assert summary["dpo_pairs_built"] >= 8, summary
        assert summary["first_token_diversify"] is False, summary
        assert summary["opsd_reflection_traces"] > 0, summary
        assert Path(summary["grpo_path"]).is_file()
        assert Path(summary["dpo_path"]).is_file()
        assert Path(summary["opsd_reflection_path"]).is_file()
        # Verify B5 corruption inspector flags 2-token EOS prefix turns and passes clean traces.
        probe_traj = tmp / "probe_trajs.jsonl"
        write_jsonl(probe_traj, [
            {
                "task_id": "bad-0", "sample_idx": 0, "diversify_tokens": 2,
                "turn_usage": [{"prompt_tokens": 100, "completion_tokens": 2}],
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ab"},
                    {"role": "assistant", "content": "real"},
                ],
            },
            {
                "task_id": "ok-0", "sample_idx": 0, "diversify_tokens": 0,
                "turn_usage": [{"prompt_tokens": 100, "completion_tokens": 42}],
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "complete answer"},
                ],
            },
        ])
        b5_report = inspect_b5_trajectories(probe_traj)
        assert b5_report["b5_corrupted"] == 1 and b5_report["clean"] == 1 and not b5_report["passed"], b5_report
        print(json.dumps({"self_test": "OK", **summary}, indent=2))
    return 0


def merge_shard_trajectories(
    shard_paths: list[Path],
    out_dir: Path,
    emit_reflections: bool = True,
    hydrated_root: Path | None = None,
) -> dict[str, Any]:
    """Merge sharded trajectories.jsonl files and emit unified GRPO, DPO, reflection, and OPSD records."""
    all_records: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for sp in shard_paths:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (str(rec.get("task_id", "")), int(rec.get("sample_idx", rec.get("rollout_idx", -1))))
                if key in seen:
                    continue
                seen.add(key)
                all_records.append(rec)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "trajectories.jsonl", all_records)
    groups_raw: dict[str, list[dict[str, Any]]] = {}
    for rec in all_records:
        if "error" not in rec and not rec.get("canary"):
            groups_raw.setdefault(str(rec["task_id"]), []).append(rec)
    grpo_groups, dpo_pairs = build_training_records(groups_raw, min_std=DAPO_MIN_STD)
    write_jsonl(out_dir / "grpo_groups.jsonl", grpo_groups)
    write_jsonl(out_dir / "dpo_pairs.jsonl", dpo_pairs)
    reflections: list[dict[str, Any]] = []
    if emit_reflections:
        reflections = build_reflection_traces(all_records, hydrated_root=hydrated_root)
        write_jsonl(out_dir / "reflections.jsonl", reflections)
    opsd_reflections = build_opsd_reflections(all_records, hydrated_root=hydrated_root)
    write_jsonl(out_dir / "opsd_reflections.jsonl", opsd_reflections)
    return {
        "mode": "merge",
        "shards": [str(p) for p in shard_paths],
        "trajectories": len(all_records),
        "tasks": len(groups_raw),
        "grpo_groups_kept": len(grpo_groups),
        "dpo_pairs_built": len(dpo_pairs),
        "reflection_traces": len(reflections),
        "opsd_reflection_traces": len(opsd_reflections),
        "out_dir": str(out_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=HERE / "envs" / "manifest.json")
    ap.add_argument("--out-dir", type=Path, default=Path("rollouts_v05"))
    ap.add_argument("--base-url", default=os.environ.get("EXTENSA_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--api-key", default=os.environ.get("EXTENSA_API_KEY", ""))
    ap.add_argument("--concurrency", type=int, default=1,
                    help="Concurrent in-flight LLM requests to extensa serve (1 keeps single-stream GPU + prefix cache hot while bwrap sandboxes overlap on CPU)")
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--adaptive-group", action="store_true",
                    help="Adaptive 2->4 group sizing: run 2 tries first, stop at 2 on trivial 2/2 pass, else run 2 more and stop at 4")
    grp_mode = ap.add_mutually_exclusive_group()
    grp_mode.add_argument("--group-by-task", dest="group_by_task", action="store_true",
                          help="Keep 1 task active at a time so Extensa's KV prefix cache stays hot across attempts (default)")
    grp_mode.add_argument("--no-group-by-task", dest="group_by_task", action="store_false",
                          help="Interleave all tasks concurrently")
    ap.set_defaults(group_by_task=True)
    ap.add_argument("--task-start", type=int, default=0, help="Inclusive task index slice start for multi-GPU sharding")
    ap.add_argument("--task-end", type=int, default=0, help="Exclusive task index slice end (0 = to end)")
    ap.add_argument("--merge-trajectories", type=Path, nargs="+", default=None,
                    help="Merge sharded trajectories.jsonl files into --out-dir and rebuild GRPO/DPO/reflections")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--sandbox", choices=["auto", "bwrap", "docker", "subprocess"], default="auto")
    ap.add_argument("--docker-image", default=os.environ.get("EXTENSA_V05_ROLLOUT_IMAGE", ""),
                    help="Container image for docker-backed tasks (required for --sandbox docker)")
    ap.add_argument("--hydrated-root", type=Path, default=None,
                    help="Directory with <task_id>/workspace and <task_id>/verify.sh for each task (required live)")
    ap.add_argument("--trusted-local-fixtures", action="store_true",
                    help="Allow the unisolated subprocess backend (trusted fixtures only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    diversify = ap.add_mutually_exclusive_group()
    diversify.add_argument(
        "--first-token-diversify", dest="first_token_diversify", action="store_true",
        help="Opt-in: sample a distinct short prefix for each rollout (off by default to avoid 2-token EOS turns)",
    )
    diversify.add_argument(
        "--no-first-token-diversify", dest="first_token_diversify", action="store_false",
        help="Disable prefix diversification and use per-rollout temperature/seed spread (default)",
    )
    ap.set_defaults(first_token_diversify=False)
    ap.add_argument("--diversify-tokens", type=int, default=2, choices=(1, 2))
    ap.add_argument("--emit-reflections", action="store_true", help="Write failed-rollout recovery traces")
    ap.add_argument("--reflection-out", type=Path, help="Optional JSONL path; enables reflection output")
    ap.add_argument("--opsd-out", type=Path, help="Optional output path for opsd_reflections.jsonl")
    ap.add_argument("--inspect-b5", type=Path, default=None,
                    help="Inspect an existing trajectories.jsonl for B5 2-token EOS / double-assistant corruption")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.inspect_b5 is not None:
        report = inspect_b5_trajectories(args.inspect_b5)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if args.merge_trajectories:
        summary = merge_shard_trajectories(
            args.merge_trajectories,
            args.out_dir,
            emit_reflections=True,
            hydrated_root=args.hydrated_root,
        )
        print(json.dumps(summary, indent=2))
        return 0
    summary = asyncio.run(run_pipeline(args))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
