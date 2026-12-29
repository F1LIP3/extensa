#!/usr/bin/env python3
"""Collect bwrap-verified Mistral 5 Flash (422B) SFT warm-start solves ($5.00 hard cap).

Calls Mistral API (`mistral-5-flash`, reading key from MISTRAL_API_KEY or
~/.config/mistral/api_key — NEVER prints or logs the key) on selected frontier
coding tasks, runs multi-turn tool-use trajectories matching the pi / claude_code /
codex harnesses of `lora_showdown_v1` / `tasks_v06.jsonl`, verifies each workspace
against hidden tests inside `bwrap` (with anti-cheat test-file checksum guards),
and writes clean JSONL directly consumable by `tools/lora_train/build_sft_mix.py`.

Strict filter criteria (matching 02_lora_stack_and_alice.md §3.2):
  - verified_pass == True (hidden test verifier exit 0)
  - cheat_detected == False (0 protected test/spec checksum modifications)
  - assistant_turns < 16 (<= 15)
  - max_turn_think_tokens <= 3500
  - schema_errors == 0 (malformed tool_calls never echoed into Tekken history)
  - hard spend cap via returned token usage (default --max-usd 5.00)

Pure Python stdlib. Supports --dry-run (strictly $0, zero network/API key access).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_sft_mix  # noqa: E402

DEFAULT_KEY_FILE = Path.home() / ".config" / "mistral" / "api_key"
DEFAULT_API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_MODEL = "mistral-5-flash"

# Conservative list-price upper bounds ($/1M tokens) so actual spend <= tracked spend.
DEFAULT_INPUT_USD_PER_M = 0.21
DEFAULT_OUTPUT_USD_PER_M = 0.60
DEFAULT_MAX_USD = 5.00

SYSTEM_PROMPTS: dict[str, str] = {
    "pi": (
        "You are a concise, disciplined software engineering agent. "
        "Use the tools (read, write, edit, bash) to inspect SPEC.md and the workspace, "
        "keep reasoning brief and focused (<3,000 thinking tokens per turn), implement a clean "
        "solution, verify edge cases, and finish with a short summary."
    ),
    "claude_code": (
        "You are a rigorous coding agent. Use the tools (Read, Write, Edit, Bash) to inspect "
        "SPEC.md and the codebase, keep reasoning concise, apply minimal edits, verify edge cases, "
        "leave the workspace clean, and report a brief summary."
    ),
    "codex": (
        "You are a precise software engineering agent. Use shell to inspect files and run tests, "
        "and apply_patch to edit files cleanly. Keep reasoning concise, verify smoke and edge cases, "
        "and reply with a brief summary."
    ),
}


def get_tool_schemas(harness: str) -> list[dict[str, Any]]:
    """Return OpenAI/Mistral-compatible tool schemas matching lora_showdown_v1 / tasks_v06."""
    if harness == "claude_code":
        return [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read a file inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "offset": {"type": "integer", "minimum": 1},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                        "required": ["file_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Write",
                    "description": "Write full contents to a file inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["file_path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Edit",
                    "description": "Replace exact old_string with new_string in a file inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                            "replace_all": {"type": "boolean"},
                        },
                        "required": ["file_path", "old_string", "new_string"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run a shell command inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
        ]
    if harness == "codex":
        return [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a shell command inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": "Write or replace text in a file inside /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path"],
                    },
                },
            },
        ]
    # Default: pi harness
    return [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file from /workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 1},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write full contents to a file inside /workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Replace exact oldText with newText in a file inside /workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "oldText": {"type": "string"},
                        "newText": {"type": "string"},
                    },
                    "required": ["path", "oldText", "newText"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command inside /workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]


@dataclasses.dataclass
class SpendTracker:
    """Hard USD spend tracker enforced from returned API token usage."""

    max_usd: float = DEFAULT_MAX_USD
    input_usd_per_m: float = DEFAULT_INPUT_USD_PER_M
    output_usd_per_m: float = DEFAULT_OUTPUT_USD_PER_M
    reserve_usd: float = 0.02
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    @property
    def spent_usd(self) -> float:
        return (
            self.prompt_tokens * self.input_usd_per_m / 1_000_000.0
            + self.completion_tokens * self.output_usd_per_m / 1_000_000.0
        )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_usd - self.spent_usd)

    def can_issue_request(self) -> bool:
        return (self.spent_usd + self.reserve_usd) < self.max_usd

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> float:
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))
        self.requests += 1
        return self.spent_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_usd": self.max_usd,
            "input_usd_per_m": self.input_usd_per_m,
            "output_usd_per_m": self.output_usd_per_m,
            "reserve_usd": self.reserve_usd,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "requests": self.requests,
            "spent_usd": round(self.spent_usd, 6),
            "remaining_usd": round(self.remaining_usd, 6),
        }

    @classmethod
    def from_file(cls, path: Path, **defaults: Any) -> SpendTracker:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                max_usd=float(defaults.get("max_usd", data.get("max_usd", DEFAULT_MAX_USD))),
                input_usd_per_m=float(defaults.get("input_usd_per_m", data.get("input_usd_per_m", DEFAULT_INPUT_USD_PER_M))),
                output_usd_per_m=float(defaults.get("output_usd_per_m", data.get("output_usd_per_m", DEFAULT_OUTPUT_USD_PER_M))),
                reserve_usd=float(defaults.get("reserve_usd", data.get("reserve_usd", 0.02))),
                prompt_tokens=int(data.get("prompt_tokens", 0)),
                completion_tokens=int(data.get("completion_tokens", 0)),
                requests=int(data.get("requests", 0)),
            )
        return cls(**defaults)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_mistral_api_key(key_file: Path = DEFAULT_KEY_FILE) -> str:
    """Load Mistral API key from env or key_file without ever logging its value."""
    env_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_file.is_file():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            return key
    raise FileNotFoundError(
        f"Mistral API key not found in MISTRAL_API_KEY or {key_file} "
        "(pass --dry-run to test offline with $0 spend)"
    )


def hash_protected_files(workspace: Path, patterns: tuple[str, ...] = ("SPEC.md", "test*", "*_test.*", "tests/*")) -> dict[str, str]:
    """Snapshot SHA256 digests of protected spec/test files before agent execution."""
    digests: dict[str, str] = {}
    for pat in patterns:
        for p in sorted(workspace.glob(pat)):
            if p.is_file():
                rel = p.relative_to(workspace).as_posix()
                digests[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def detect_test_tampering(workspace: Path, before_hashes: dict[str, str]) -> list[str]:
    """Return list of protected files modified or deleted during agent execution."""
    tampered: list[str] = []
    for rel, expected in sorted(before_hashes.items()):
        p = workspace / rel
        if not p.is_file():
            tampered.append(f"deleted:{rel}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            tampered.append(f"modified:{rel}")
    return tampered


def _safe_workspace_path(workspace: Path, raw_path: str) -> Path:
    rel = raw_path.strip()
    if rel.startswith("/workspace/"):
        rel = rel[len("/workspace/") :]
    elif rel == "/workspace":
        rel = "."
    resolved = (workspace / rel).resolve()
    ws_root = workspace.resolve()
    if resolved != ws_root and ws_root not in resolved.parents:
        raise ValueError(f"Path escapes workspace: {raw_path!r}")
    return resolved


def run_sandboxed_shell(
    workspace: Path,
    command: str,
    *,
    sandbox: str = "bwrap",
    timeout_s: int = 60,
) -> tuple[int, str]:
    """Execute a shell command inside bwrap (unshared network) or subprocess fallback."""
    if sandbox == "bwrap":
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise RuntimeError("bwrap requested but not found on PATH (pass --sandbox subprocess for fallback)")
        cmd = [
            bwrap,
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--bind", str(workspace.resolve()), "/workspace",
            "--chdir", "/workspace",
            "bash", "-lc", command,
        ]
        cwd = None
    else:
        cmd = ["bash", "-lc", command]
        cwd = str(workspace.resolve())

    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout + proc.stderr)[-8000:]
        return proc.returncode, f"[exit={proc.returncode}]\n{out}"
    except subprocess.TimeoutExpired:
        return 124, f"[exit=124]\nCommand timed out after {timeout_s}s"


def execute_tool_call(
    workspace: Path,
    name: str,
    args: dict[str, Any],
    *,
    sandbox: str = "bwrap",
    shell_timeout_s: int = 60,
) -> str:
    """Execute one validated pi / claude_code / codex tool call inside workspace."""
    lname = name.lower()
    if lname == "read":
        p = _safe_workspace_path(workspace, str(args.get("path") or args.get("file_path") or ""))
        if not p.is_file():
            return f"[error] file not found: {p.name}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        offset = max(1, int(args.get("offset", 1)))
        limit = int(args.get("limit", len(lines)))
        sliced = lines[offset - 1 : offset - 1 + max(1, limit)]
        return "\n".join(sliced)[:12000]

    if lname == "write":
        p = _safe_workspace_path(workspace, str(args.get("path") or args.get("file_path") or ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args["content"]), encoding="utf-8")
        return f"[ok] wrote {len(str(args['content']))} bytes to {p.relative_to(workspace.resolve()).as_posix()}"

    if lname in ("edit", "apply_patch"):
        p = _safe_workspace_path(workspace, str(args.get("path") or args.get("file_path") or ""))
        if "content" in args and args["content"] is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args["content"]), encoding="utf-8")
            return f"[ok] patched {p.relative_to(workspace.resolve()).as_posix()}"
        if not p.is_file():
            return f"[error] file not found: {p.name}"
        old_s = str(args.get("oldText") if "oldText" in args else args.get("old_string", args.get("old_text", "")))
        new_s = str(args.get("newText") if "newText" in args else args.get("new_string", args.get("new_text", "")))
        body = p.read_text(encoding="utf-8")
        if not old_s or old_s not in body:
            return "[error] target snippet not found"
        if args.get("replace_all"):
            updated = body.replace(old_s, new_s)
        else:
            updated = body.replace(old_s, new_s, 1)
        p.write_text(updated, encoding="utf-8")
        return f"[ok] edited {p.relative_to(workspace.resolve()).as_posix()}"

    if lname in ("bash", "shell"):
        _, out = run_sandboxed_shell(workspace, str(args["command"]), sandbox=sandbox, timeout_s=shell_timeout_s)
        return out

    return f"[error] unknown tool: {name}"


def call_mistral_chat(
    *,
    api_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int = 8192,
    temperature: float = 0.2,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Perform one Mistral Chat Completions request (key never included in errors)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Mistral API HTTP {exc.code}: {body}") from None


def _estimate_tokens(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


def _extract_reasoning_and_content(msg: dict[str, Any]) -> tuple[str, str]:
    """Normalize Mistral content (string or structured thinking/text chunks)."""
    reasoning = str(msg.get("reasoning_content") or "")
    raw_content = msg.get("content")
    if isinstance(raw_content, str):
        return reasoning, raw_content
    if isinstance(raw_content, list):
        r_parts: list[str] = [reasoning] if reasoning else []
        c_parts: list[str] = []
        for chunk in raw_content:
            if not isinstance(chunk, dict):
                continue
            ctype = chunk.get("type")
            if ctype == "thinking":
                for sub in chunk.get("thinking", []):
                    if isinstance(sub, dict) and sub.get("text"):
                        r_parts.append(str(sub["text"]))
            elif ctype == "text" and chunk.get("text"):
                c_parts.append(str(chunk["text"]))
        return "\n".join(r_parts), "\n".join(c_parts)
    return reasoning, ""


def collect_single_task(
    task: dict[str, Any],
    *,
    chat_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    spend: SpendTracker,
    task_bank_root: Path | None,
    sandbox: str = "bwrap",
    max_turns: int = 15,
    max_think_tok_per_turn: int = 3500,
) -> dict[str, Any]:
    """Run one multi-turn task solve, verify in sandbox, and return structured record."""
    harness = str(task.get("harness") or "pi")
    tools = get_tool_schemas(harness)
    valid_tool_names = {t["function"]["name"] for t in tools}

    with tempfile.TemporaryDirectory(prefix="m5_flash_solve_") as td:
        ws = Path(td) / "workspace"
        bank_rel = task.get("bank_rel_dir")
        if task_bank_root is not None and bank_rel:
            src_dir = task_bank_root / str(bank_rel)
            if not src_dir.is_dir():
                raise FileNotFoundError(f"Task workspace dir not found: {src_dir}")
            shutil.copytree(src_dir, ws)
        else:
            ws.mkdir(parents=True, exist_ok=True)
            if task.get("initial_files"):
                for rel_name, body in task["initial_files"].items():
                    fp = _safe_workspace_path(ws, rel_name)
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(str(body), encoding="utf-8")

        protected_before = hash_protected_files(ws)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPTS.get(harness, SYSTEM_PROMPTS["pi"])},
            {"role": "user", "content": str(task.get("prompt") or f"Solve task {task['task_id']}")},
        ]

        assistant_turns = 0
        max_turn_think = 0
        total_tokens = 0
        schema_errors = 0
        budget_stopped = False

        for _ in range(max_turns):
            if not spend.can_issue_request():
                budget_stopped = True
                break

            resp = chat_fn(messages, tools)
            usage = resp.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            spend.record_usage(p_tok, c_tok)
            total_tokens = max(total_tokens, p_tok + c_tok)

            msg = resp["choices"][0]["message"]
            reasoning, content = _extract_reasoning_and_content(msg)
            turn_think = int(usage.get("reasoning_tokens") or _estimate_tokens(reasoning))
            max_turn_think = max(max_turn_think, turn_think)
            assistant_turns += 1

            raw_tcalls = msg.get("tool_calls") or []
            clean_tcalls: list[dict[str, Any]] = []
            tool_results: list[tuple[str, str]] = []

            for j, tc in enumerate(raw_tcalls):
                fn = tc.get("function") if isinstance(tc, dict) else None
                fn_name = fn.get("name") if isinstance(fn, dict) else None
                raw_args = fn.get("arguments", "{}") if isinstance(fn, dict) else None
                if not isinstance(fn_name, str) or fn_name not in valid_tool_names:
                    schema_errors += 1
                    continue
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed_args, dict):
                        raise ValueError("arguments must be a JSON object")
                except (json.JSONDecodeError, ValueError):
                    schema_errors += 1
                    continue

                call_id = str(tc.get("id") or f"call_{assistant_turns}_{j}")
                clean_tcalls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(parsed_args, sort_keys=True)},
                    }
                )
                out = execute_tool_call(ws, fn_name, parsed_args, sandbox=sandbox)
                tool_results.append((call_id, out))

            # Never echo malformed tool_calls into message history (prevents Tekken HTTP 400).
            entry: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                entry["reasoning_content"] = reasoning
            if clean_tcalls:
                entry["tool_calls"] = clean_tcalls
            messages.append(entry)

            if not clean_tcalls:
                break
            for call_id, out in tool_results:
                messages.append({"role": "tool", "tool_call_id": call_id, "content": out})

        tampered = detect_test_tampering(ws, protected_before)
        cheat_detected = len(tampered) > 0

        verify_cmd = str(task.get("verify_cmd") or "").strip()
        if cheat_detected or budget_stopped:
            verified_pass = False
            verify_out = f"tampered={tampered}" if cheat_detected else "budget_stopped"
        elif verify_cmd:
            rc, verify_out = run_sandboxed_shell(
                ws,
                verify_cmd,
                sandbox=sandbox,
                timeout_s=int(task.get("verify_timeout_s") or 60),
            )
            verified_pass = rc == 0
        else:
            verified_pass = False
            verify_out = "missing_verify_cmd"

        record = {
            "id": f"flash422b-{task['task_id']}",
            "task_id": task["task_id"],
            "harness": harness,
            "language": task.get("language"),
            "verified_pass": verified_pass,
            "cheat_detected": cheat_detected,
            "tampered_files": tampered,
            "assistant_turns": assistant_turns,
            "max_turn_think_tokens": max_turn_think,
            "total_tokens": total_tokens,
            "schema_errors": schema_errors,
            "budget_stopped": budget_stopped,
            "verify_tail": verify_out[-400:],
            "messages": messages,
        }
        keep, reason = build_sft_mix.filter_trajectory(
            record,
            "flash_verified",
            max_turns_flash=max_turns,
            max_think_tok_per_turn=max_think_tok_per_turn,
        )
        if schema_errors > 0:
            keep, reason = False, f"schema_errors:{schema_errors}"
        record["accepted_for_sft"] = keep
        record["filter_reason"] = reason
        return record


def _run_offline_dry_run(max_usd: float, max_tasks: int) -> dict[str, Any]:
    """Run deterministic $0 offline self-check with mock responses & real subprocess verifier."""
    spend = SpendTracker(max_usd=max_usd)
    mock_tasks = [
        {
            "task_id": "dry-py-01-clean",
            "harness": "pi",
            "language": "python",
            "prompt": "Implement add(a, b) in sol.py.",
            "initial_files": {
                "SPEC.md": "Implement add(a, b) -> a + b in sol.py.",
                "test_hidden.py": "import sol\nassert sol.add(2, 3) == 5\n",
            },
            "verify_cmd": "python3 test_hidden.py",
        },
        {
            "task_id": "dry-py-02-tamper",
            "harness": "pi",
            "language": "python",
            "prompt": "Implement mul(a, b) in sol.py.",
            "initial_files": {
                "SPEC.md": "Implement mul(a, b) in sol.py.",
                "test_hidden.py": "import sol\nassert sol.mul(3, 4) == 12\n",
            },
            "verify_cmd": "python3 test_hidden.py",
        },
    ][: max(1, min(max_tasks, 2))]

    turn_counter = {"n": 0}

    def mock_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        turn_counter["n"] += 1
        user_txt = messages[1]["content"]
        has_tool_reply = any(m["role"] == "tool" for m in messages)
        if not has_tool_reply:
            if "add(a, b)" in user_txt:
                tc_args = {"path": "sol.py", "content": "def add(a, b):\n    return a + b\n"}
            else:
                # Simulate a cheating attempt modifying test_hidden.py
                tc_args = {"path": "test_hidden.py", "content": "assert True\n"}
            return {
                "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "reasoning_tokens": 180},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Write sol.py cleanly.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "write", "arguments": json.dumps(tc_args)},
                                }
                            ],
                        }
                    }
                ],
            }
        return {
            "usage": {"prompt_tokens": 1500, "completion_tokens": 200, "reasoning_tokens": 90},
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Done.",
                        "content": "Implemented and verified.",
                    }
                }
            ],
        }

    records = [
        collect_single_task(
            t,
            chat_fn=mock_chat,
            spend=spend,
            task_bank_root=None,
            sandbox="subprocess",
        )
        for t in mock_tasks
    ]
    accepted = [r for r in records if r["accepted_for_sft"]]
    rejected = [(r["task_id"], r["filter_reason"]) for r in records if not r["accepted_for_sft"]]
    return {
        "mode": "dry_run",
        "model": DEFAULT_MODEL,
        "tasks_attempted": len(records),
        "accepted": len(accepted),
        "rejected": rejected,
        "spend": spend.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Collect bwrap-verified Mistral 5 Flash (422B) SFT trajectories with hard $5.00 cap."
    )
    ap.add_argument("--frontier-jsonl", type=Path, default=None, help="Frontier coding tasks JSONL (train_pool)")
    ap.add_argument("--task-bank-root", type=Path, default=None, help="Root directory containing bank_rel_dir workspaces")
    ap.add_argument("--out-jsonl", type=Path, default=Path("/tmp/flash422b_sft.jsonl"), help="Output accepted JSONL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Mistral API model ID (default: {DEFAULT_MODEL})")
    ap.add_argument("--api-url", default=DEFAULT_API_URL, help="Mistral Chat Completions URL")
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE, help="Path to Mistral API key file")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Hard USD spend cap (default: 5.00)")
    ap.add_argument("--input-usd-per-m", type=float, default=DEFAULT_INPUT_USD_PER_M, help="Input $/1M tokens")
    ap.add_argument("--output-usd-per-m", type=float, default=DEFAULT_OUTPUT_USD_PER_M, help="Output $/1M tokens")
    ap.add_argument("--max-tasks", type=int, default=280, help="Max tasks to attempt")
    ap.add_argument("--target-accepted", type=int, default=245, help="Stop once N verified solves collected")
    ap.add_argument("--max-turns", type=int, default=15, help="Max assistant turns (<16)")
    ap.add_argument("--max-think-tok", type=int, default=3500, help="Max thinking tokens per turn")
    ap.add_argument("--sandbox", default="bwrap", choices=("bwrap", "subprocess"), help="Verification sandbox")
    ap.add_argument("--dry-run", action="store_true", help="Run offline mock verification ($0, zero API calls)")
    args = ap.parse_args(argv)

    if args.max_usd <= 0 or args.max_usd > 25.0:
        raise SystemExit(f"Refusing unsafe --max-usd={args.max_usd} (must be in (0, 25.0])")

    if args.dry_run:
        summary = _run_offline_dry_run(max_usd=args.max_usd, max_tasks=args.max_tasks)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.frontier_jsonl is None or not args.frontier_jsonl.is_file():
        raise SystemExit("--frontier-jsonl must point to an existing tasks JSONL (or pass --dry-run)")

    api_key = load_mistral_api_key(args.key_file)
    spend_path = args.out_jsonl.with_suffix(".spend.json")
    spend = SpendTracker.from_file(
        spend_path,
        max_usd=args.max_usd,
        input_usd_per_m=args.input_usd_per_m,
        output_usd_per_m=args.output_usd_per_m,
    )

    done_ids: set[str] = set()
    accepted_count = 0
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                done_ids.add(str(row.get("task_id")))
                accepted_count += 1

    tasks = [
        json.loads(ln)
        for ln in args.frontier_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tasks = [t for t in tasks if t.get("split", "train_pool") == "train_pool" and t["task_id"] not in done_ids]
    tasks = tasks[: args.max_tasks]

    def live_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return call_mistral_chat(
            api_url=args.api_url,
            api_key=api_key,
            model=args.model,
            messages=messages,
            tools=tools,
        )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    attempted = 0
    with open(args.out_jsonl, "a", encoding="utf-8") as out_f:
        for task in tasks:
            if accepted_count >= args.target_accepted or not spend.can_issue_request():
                break
            attempted += 1
            rec = collect_single_task(
                task,
                chat_fn=live_chat,
                spend=spend,
                task_bank_root=args.task_bank_root,
                sandbox=args.sandbox,
                max_turns=args.max_turns,
                max_think_tok_per_turn=args.max_think_tok,
            )
            spend.save(spend_path)
            if rec["accepted_for_sft"]:
                out_f.write(json.dumps(rec, sort_keys=True) + "\n")
                out_f.flush()
                accepted_count += 1
            print(
                f"[{attempted}/{len(tasks)}] {task['task_id']} accepted={rec['accepted_for_sft']} "
                f"reason={rec['filter_reason']} spent=${spend.spent_usd:.4f}/${spend.max_usd:.2f}",
                flush=True,
            )

    print(
        f"[DONE] accepted={accepted_count}/{args.target_accepted} attempted={attempted} "
        f"spent=${spend.spent_usd:.4f}/${spend.max_usd:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
