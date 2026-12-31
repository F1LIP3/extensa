#!/usr/bin/env python3
"""Ephemeral RunPod 1x H200 LoRA controller with strict budget & pod-ID guardrails.

Pure Python stdlib GraphQL client (`https://api.runpod.io/graphql`, reading key from
RUNPOD_API_KEY or ~/.config/runpod/api_key — NEVER prints or logs the key).

Safety invariants (all unit-tested in tests/test_lora_runners.py):
  1. Strict pod-ID isolation: records ONLY its own newly spawned pod ID in a local
     state file and refuses to inspect/stop/terminate any other pod on the account.
  2. Live balance & hard USD cap (--max-usd 35.0 default; remaining cap configurable):
     checks live RunPod clientBalance AND persistent cumulative spend ledger before
     creating any pod; clamps --max-minutes so a single run can never exceed budget.
  3. Guaranteed auto-termination: try/finally + SIGINT/SIGTERM handlers download
     output artifacts first and always terminate the owned pod (with retry + verify),
     plus a stdio-detached remote timeout self-destruct fallback if SSH disconnects.
  4. Battle-tested H200 container hardening (from live Gate G2 & Stage-1 SFT runs):
     - Image: runpod/pytorch:3.1.1-cu1281-torch291-ubuntu2404 + PUBLIC_KEY + supportPublicIp
     - Volume: 220 GB workspace (59 GB base + 63 GB UNSLOTH_NEMOCHONK_CACHE + overlays)
     - PEP 668 safe: `uv pip install --break-system-packages`
     - Rsync safe on RunPod mounts: `-rlDz --no-owner --no-group --no-perms`
     - vLLM RLVR rollouts: `--dtype bfloat16 --max-num-seqs 64` + `flashinfer-cubin`
       serving a <2-min hardlinked BF16 dense-merged overlay (`merge_dense_overlay.py`)
       so the 44.6 GiB MXFP4 expert shards stay untouched zero-copy hardlinks.

Supports --dry-run (strictly $0, zero API calls, zero pod creation).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_KEY_FILE = Path.home() / ".config" / "runpod" / "api_key"
DEFAULT_SSH_PUB_FILE = Path.home() / ".ssh" / "id_ed25519.pub"
DEFAULT_SSH_KEY_FILE = Path.home() / ".ssh" / "id_ed25519"
RUNPOD_GQL_URL = "https://api.runpod.io/graphql"
DEFAULT_GPU_ID = "NVIDIA H200"
DEFAULT_RATE_USD_PER_HR = 5.29
DEFAULT_IMAGE = "runpod/pytorch:3.1.1-cu1281-torch291-ubuntu2404"
DEFAULT_MAX_USD = 35.0
DEFAULT_BALANCE_BUFFER_USD = 2.0

MODE_DEFAULT_MINUTES: dict[str, int] = {
    "smoke": 20,
    "sft": 75,
    "rlvr": 95,
}


@dataclasses.dataclass
class BudgetDecision:
    allowed: bool
    reason: str
    effective_max_minutes: int
    estimated_run_usd: float
    cumulative_spent_usd: float
    remaining_cap_usd: float
    live_balance_usd: float


class PodIsolationError(RuntimeError):
    """Raised when an operation targets a pod ID not owned by this runner."""


class BudgetGuardError(RuntimeError):
    """Raised when balance or cumulative spend violates hard USD guardrails."""


def load_runpod_api_key(key_file: Path = DEFAULT_KEY_FILE) -> str:
    """Load RunPod API key from env or file without ever printing its value."""
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_file.is_file():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            return key
    raise FileNotFoundError(
        f"RunPod API key not found in RUNPOD_API_KEY or {key_file} "
        "(pass --dry-run to validate offline with $0 spend)"
    )


def gql(api_key: str, query: str, variables: dict[str, Any] | None = None, timeout_s: int = 30) -> dict[str, Any]:
    """Execute one RunPod GraphQL request (never leaks api_key in errors)."""
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        RUNPOD_GQL_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "extensa-m5-h200-runner/1.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"RunPod GraphQL HTTP {exc.code}: {err_body}") from None
    if "errors" in out and out["errors"]:
        raise RuntimeError(f"RunPod GraphQL error: {out['errors']}")
    return out["data"]


def read_spend_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.is_file():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {"cumulative_spent_usd": 0.0, "runs": []}


def record_run_spend(
    ledger_path: Path,
    *,
    pod_id: str,
    mode: str,
    round_id: int | None,
    elapsed_s: float,
    rate_usd_per_hr: float,
    status: str,
) -> dict[str, Any]:
    ledger = read_spend_ledger(ledger_path)
    run_usd = max(0.0, elapsed_s / 3600.0) * rate_usd_per_hr
    ledger["cumulative_spent_usd"] = round(float(ledger.get("cumulative_spent_usd", 0.0)) + run_usd, 6)
    ledger.setdefault("runs", []).append(
        {
            "pod_id": pod_id,
            "mode": mode,
            "round_id": round_id,
            "elapsed_s": round(elapsed_s, 1),
            "rate_usd_per_hr": rate_usd_per_hr,
            "estimated_usd": round(run_usd, 6),
            "status": status,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ledger


def evaluate_budget_guard(
    *,
    live_balance_usd: float,
    cumulative_spent_usd: float,
    max_usd: float,
    requested_minutes: int,
    rate_usd_per_hr: float,
    balance_buffer_usd: float = DEFAULT_BALANCE_BUFFER_USD,
    min_run_minutes: int = 5,
) -> BudgetDecision:
    """Evaluate hard USD cap & live account balance before spawning a pod."""
    if rate_usd_per_hr <= 0.0 or not math.isfinite(rate_usd_per_hr):
        raise ValueError(f"Invalid rate_usd_per_hr={rate_usd_per_hr}")
    if requested_minutes < min_run_minutes:
        raise ValueError(f"requested_minutes={requested_minutes} < min_run_minutes={min_run_minutes}")

    remaining_cap = max(0.0, max_usd - cumulative_spent_usd)
    spendable_balance = max(0.0, live_balance_usd - balance_buffer_usd)
    effective_usd_ceiling = min(remaining_cap, spendable_balance)

    max_affordable_minutes = int(math.floor((effective_usd_ceiling / rate_usd_per_hr) * 60.0))
    effective_minutes = min(requested_minutes, max_affordable_minutes)
    estimated_run_usd = round((effective_minutes / 60.0) * rate_usd_per_hr, 4)

    if remaining_cap <= 0.0:
        return BudgetDecision(
            allowed=False,
            reason=f"cumulative spend ${cumulative_spent_usd:.2f} already reached cap ${max_usd:.2f}",
            effective_max_minutes=0,
            estimated_run_usd=0.0,
            cumulative_spent_usd=cumulative_spent_usd,
            remaining_cap_usd=remaining_cap,
            live_balance_usd=live_balance_usd,
        )
    if effective_minutes < min_run_minutes:
        return BudgetDecision(
            allowed=False,
            reason=(
                f"insufficient budget/balance for >= {min_run_minutes} min at ${rate_usd_per_hr:.2f}/hr "
                f"(balance=${live_balance_usd:.2f}, buffer=${balance_buffer_usd:.2f}, "
                f"remaining_cap=${remaining_cap:.2f}, max_affordable={max_affordable_minutes}m)"
            ),
            effective_max_minutes=effective_minutes,
            estimated_run_usd=estimated_run_usd,
            cumulative_spent_usd=cumulative_spent_usd,
            remaining_cap_usd=remaining_cap,
            live_balance_usd=live_balance_usd,
        )

    return BudgetDecision(
        allowed=True,
        reason="ok",
        effective_max_minutes=effective_minutes,
        estimated_run_usd=estimated_run_usd,
        cumulative_spent_usd=cumulative_spent_usd,
        remaining_cap_usd=remaining_cap,
        live_balance_usd=live_balance_usd,
    )


class OwnedPodGuard:
    """Guarantees this runner ONLY ever touches pod IDs it created itself."""

    def __init__(self, state_file: Path):
        self.state_file = state_file

    def read_owned_pod_id(self) -> str | None:
        if not self.state_file.is_file():
            return None
        data = json.loads(self.state_file.read_text(encoding="utf-8"))
        pid = data.get("pod_id")
        return str(pid) if pid else None

    def register_owned_pod(self, pod_id: str, meta: dict[str, Any]) -> None:
        existing = self.read_owned_pod_id()
        if existing is not None and existing != pod_id:
            raise PodIsolationError(
                f"State file {self.state_file} already tracks active owned pod {existing!r}; "
                f"refusing to overwrite with {pod_id!r}"
            )
        payload = {"pod_id": pod_id, **meta}
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def assert_owned(self, pod_id: str) -> None:
        owned = self.read_owned_pod_id()
        if not owned or pod_id != owned:
            raise PodIsolationError(
                f"Refusing to operate on non-owned pod_id={pod_id!r} (owned={owned!r})"
            )

    def clear_owned_pod(self, pod_id: str) -> None:
        self.assert_owned(pod_id)
        if self.state_file.is_file():
            self.state_file.unlink()


def render_remote_script(
    *,
    mode: str,
    round_id: int,
    max_minutes: int,
    model_id: str,
    rank: int,
    alpha: int,
    sft_steps: int,
    rlvr_steps: int,
) -> str:
    """Build the hardened remote H200 shell script with stdio-detached timeout watchdog."""
    max_sec = max(60, int(max_minutes) * 60)
    self_destruct_sec = max_sec + 120

    legacy_flag = " --legacy-dense-r64" if (rank == 64 and alpha == 128) else ""
    if mode == "smoke":
        work_cmd = (
            "python3 /workspace/extensa/tools/lora_train/run_unsloth_sft.py "
            f"--smoke --model /workspace/model --out-dir /workspace/out/smoke_g2 "
            f"--rank {rank} --alpha {alpha}{legacy_flag}\n"
            "python3 /workspace/extensa/tools/export_unsloth_lora_to_extensa.py "
            "--in-dir /workspace/out/smoke_g2/extensa_lora --already-checkpoint-indexed --verify-only --json "
            "> /workspace/out/smoke_g2/verify.json"
        )
    elif mode == "sft":
        work_cmd = (
            "python3 /workspace/extensa/tools/lora_train/run_unsloth_sft.py "
            f"--model /workspace/model --dataset /workspace/data/stage1_sft_mix.jsonl "
            f"--out-dir /workspace/out/stage1_sft --rank {rank} --alpha {alpha}{legacy_flag} --max-steps {sft_steps}"
        )
    elif mode == "rlvr":
        work_cmd = (
            "# Step 1: Build <2-min hardlinked BF16 dense-merged overlay (44.6 GiB MXFP4 shards untouched)\n"
            "python3 /workspace/extensa/tools/lora_train/merge_dense_overlay.py "
            "--base-model-dir /workspace/model "
            "--adapter-dir /workspace/data/init_extensa_lora "
            "--out-dir /workspace/merged_overlay --json > /workspace/out/rlvr_r"
            f"{round_id}_overlay.json\n"
            "# Step 2: Ensure isolated vLLM nightly venv with flashinfer-cubin + --dtype bfloat16\n"
            "if [ ! -x /workspace/vllm-venv/bin/vllm ]; then\n"
            "  uv venv /workspace/vllm-venv --python 3.12\n"
            "  uv pip install --python /workspace/vllm-venv/bin/python --pre vllm "
            "--extra-index-url https://wheels.vllm.ai/nightly flashinfer-cubin\n"
            "fi\n"
            "# Step 3: Collect or verify rollouts (fail-closed if neither pre-verified rollouts nor tasks exist)\n"
            f"ROLLOUT_DIR=/workspace/data/rollouts_r{round_id}\n"
            f"if [ ! -s /workspace/data/rollouts_r{round_id}.jsonl ]; then\n"
            "  test -s /workspace/data/tasks.jsonl\n"
            "  /workspace/vllm-venv/bin/vllm serve /workspace/merged_overlay "
            "--dtype bfloat16 --tokenizer-mode mistral --config-format mistral --load-format mistral "
            "--language-model-only --max-model-len 32768 --max-num-seqs 64 "
            "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}' "
            "--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice "
            "--port 8000 > /workspace/out/vllm_r"
            f"{round_id}.log 2>&1 &\n"
            "  VLLM_PID=$!\n"
            "  trap 'kill \"$VLLM_PID\" 2>/dev/null || true' EXIT\n"
            "  for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health && break; sleep 2; done\n"
            "  python3 /workspace/extensa/tools/lora_train/batched_rollout_engine.py "
            "--backend extensa --endpoints http://127.0.0.1:8000 "
            "--tasks /workspace/data/tasks.jsonl --output \"$ROLLOUT_DIR\" --max-tokens 16384 --lora-scale 1.0\n"
            "  cat \"$ROLLOUT_DIR\"/*.jsonl > /workspace/data/rollouts_r"
            f"{round_id}.jsonl\n"
            "  kill \"$VLLM_PID\" 2>/dev/null || true\n"
            "  wait \"$VLLM_PID\" 2>/dev/null || true\n"
            "fi\n"
            f"test -s /workspace/data/rollouts_r{round_id}.jsonl\n"
            "# Step 4: On-policy CISPO + base reverse-KL (disable_adapter) + 25% locked replay update\n"
            f"python3 /workspace/extensa/tools/lora_train/run_rlvr_round.py "
            f"--round-id {round_id} --model /workspace/model "
            f"--init-adapter /workspace/data/init_peft_lora "
            f"--rollouts-jsonl /workspace/data/rollouts_r{round_id}.jsonl "
            f"--replay-jsonl /workspace/data/replay_pool.jsonl "
            f"--out-dir /workspace/out/rlvr_r{round_id} --rank {rank} --alpha {alpha}{legacy_flag} --steps {rlvr_steps}"
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    return f"""#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_home
export UNSLOTH_NEMOCHONK_CACHE=/workspace/unsloth_nemochonk_cache
export HF_XET_HIGH_PERFORMANCE=1
export UNSLOTH_MXFP4_KEEP_PACKED=1
export CUDA_MODULE_LOADING=EAGER
mkdir -p "$HF_HOME" "$UNSLOTH_NEMOCHONK_CACHE" /workspace/out

# Remote belt-and-suspenders watchdog (stdio detached so SSH exits cleanly on error).
(
  sleep {self_destruct_sec}
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${{RUNPOD_POD_ID:-}}" ]; then
    runpodctl remove pod "$RUNPOD_POD_ID" || true
  fi
  kill -TERM 1 2>/dev/null || true
) </dev/null >/dev/null 2>&1 &
WD_PID=$!
trap 'kill "$WD_PID" 2>/dev/null || true' EXIT

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
PY_BIN=$(which python3)
uv pip install --python "$PY_BIN" --break-system-packages --quiet \
  huggingface_hub hf_xet mistral-common datasets trl peft accelerate bitsandbytes \
  flash-linear-attention tyro cut_cross_entropy protobuf sentencepiece
uv pip install --python "$PY_BIN" --break-system-packages --quiet --no-deps \
  "git+https://github.com/unslothai/unsloth_zoo.git" "git+https://github.com/unslothai/unsloth.git"

if [ ! -f /workspace/model/params.json ]; then
  python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{model_id}", local_dir="/workspace/model")'
fi

timeout --signal=TERM --kill-after=30 {max_sec} bash -lc '
set -euo pipefail
{work_cmd}
'
echo "[REMOTE DONE] mode={mode}"
"""


def query_account_and_h200_rate(api_key: str, gpu_id: str = DEFAULT_GPU_ID, secure_cloud: bool = True) -> tuple[float, float, str | None]:
    """Return (live_balance_usd, live_rate_usd_per_hr, stock_status)."""
    data = gql(
        api_key,
        """
        query($gpuCount: Int!, $secure: Boolean!) {
          myself { clientBalance currentSpendPerHr spendLimit }
          gpuTypes {
            id securePrice communityPrice
            lowestPrice(input: { gpuCount: $gpuCount, secureCloud: $secure, minMemoryInGb: 120, minVcpuCount: 8 }) {
              uninterruptablePrice stockStatus
            }
          }
        }
        """,
        {"gpuCount": 1, "secure": secure_cloud},
    )
    balance = float(data["myself"]["clientBalance"])
    for g in data["gpuTypes"]:
        if g["id"] == gpu_id:
            lp = g.get("lowestPrice") or {}
            price = lp.get("uninterruptablePrice") or (g["securePrice"] if secure_cloud else g["communityPrice"])
            if price is None:
                raise RuntimeError(f"No live price available for {gpu_id} (secure={secure_cloud})")
            return balance, float(price), lp.get("stockStatus")
    raise RuntimeError(f"GPU type {gpu_id!r} not found in RunPod gpuTypes")


def deploy_h200_pod(
    api_key: str,
    *,
    pod_name: str,
    gpu_id: str,
    image: str,
    volume_gb: int,
    container_disk_gb: int,
    secure_cloud: bool,
    ssh_pub_key: str | None = None,
    network_volume_id: str | None = None,
    datacenter_id: str | None = None,
) -> dict[str, Any]:
    """Create a single ephemeral 1x H200 pod with public IP and SSH key injection."""
    pod_input: dict[str, Any] = {
        "cloudType": "SECURE" if secure_cloud else "COMMUNITY",
        "gpuCount": 1,
        "gpuTypeId": gpu_id,
        "name": pod_name,
        "imageName": image,
        "containerDiskInGb": container_disk_gb,
        "ports": "22/tcp",
        "startSsh": True,
        "supportPublicIp": True,
        "minMemoryInGb": 120,
        "minVcpuCount": 8,
    }
    if ssh_pub_key:
        pod_input["env"] = [{"key": "PUBLIC_KEY", "value": ssh_pub_key}]
    if network_volume_id:
        pod_input["networkVolumeId"] = network_volume_id
        pod_input["volumeMountPath"] = "/workspace"
    else:
        pod_input["volumeInGb"] = volume_gb
        pod_input["volumeMountPath"] = "/workspace"
    if datacenter_id:
        pod_input["dataCenterId"] = datacenter_id

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus costPerHr
      }
    }
    """
    return gql(api_key, mutation, {"input": pod_input})["podFindAndDeployOnDemand"]


def get_pod_status(api_key: str, pod_id: str) -> dict[str, Any] | None:
    query = """
    query($podId: String!) {
      pod(input: { podId: $podId }) {
        id name desiredStatus costPerHr
        runtime { ports { ip isIpPublic privatePort publicPort type } }
      }
    }
    """
    return gql(api_key, query, {"podId": pod_id}).get("pod")


def terminate_owned_pod(
    api_key: str,
    guard: OwnedPodGuard,
    pod_id: str,
    *,
    gql_fn=gql,
    retries: int = 5,
    sleep_s: float = 2.0,
) -> None:
    """Strictly verify ownership, terminate pod_id, verify gone, and clear state file."""
    guard.assert_owned(pod_id)
    mutation = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            gql_fn(api_key, mutation, {"input": {"podId": pod_id}})
            remaining = gql_fn(
                api_key,
                "query($podId: String!) { pod(input: { podId: $podId }) { id desiredStatus } }",
                {"podId": pod_id},
            ).get("pod")
            if remaining is None:
                guard.clear_owned_pod(pod_id)
                return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt < retries:
            time.sleep(sleep_s)
    raise RuntimeError(f"Failed to verify termination of owned pod {pod_id!r}: {last_err}")


def wait_for_pod_ssh(api_key: str, pod_id: str, timeout_s: int = 420) -> tuple[str, int]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        pod = get_pod_status(api_key, pod_id)
        if pod and pod.get("runtime") and pod["runtime"].get("ports"):
            for p in pod["runtime"]["ports"]:
                if int(p.get("privatePort", 0)) == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
                    return str(p["ip"]), int(p["publicPort"])
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting {timeout_s}s for SSH on owned pod {pod_id}")


def build_dry_run_plan(args: argparse.Namespace) -> dict[str, Any]:
    ledger = read_spend_ledger(args.ledger_file)
    cum_spent = float(ledger.get("cumulative_spent_usd", 0.0))
    req_min = args.max_minutes or MODE_DEFAULT_MINUTES[args.mode]
    decision = evaluate_budget_guard(
        live_balance_usd=args.dry_run_balance,
        cumulative_spent_usd=cum_spent,
        max_usd=args.max_usd,
        requested_minutes=req_min,
        rate_usd_per_hr=args.dry_run_rate,
        balance_buffer_usd=args.balance_buffer_usd,
    )
    script = render_remote_script(
        mode=args.mode,
        round_id=args.round,
        max_minutes=max(5, decision.effective_max_minutes or req_min),
        model_id=args.model,
        rank=args.rank,
        alpha=args.alpha,
        sft_steps=args.sft_steps,
        rlvr_steps=args.rlvr_steps,
    )
    return {
        "dry_run": True,
        "mode": args.mode,
        "round_id": args.round if args.mode == "rlvr" else None,
        "gpu_type_id": args.gpu_id,
        "image": args.image,
        "secure_cloud": not args.community_cloud,
        "volume_gb": args.volume_gb,
        "network_volume_id": args.network_volume_id,
        "state_file": str(args.state_file),
        "ledger_file": str(args.ledger_file),
        "download_dir": str(args.download_dir),
        "budget_decision": dataclasses.asdict(decision),
        "remote_script_lines": len(script.splitlines()),
        "remote_script_has_watchdog": (
            "</dev/null >/dev/null 2>&1 &" in script and "timeout --signal=TERM" in script
        ),
        "remote_script_has_workspace_cache": "UNSLOTH_NEMOCHONK_CACHE=/workspace/unsloth_nemochonk_cache" in script,
        "remote_script_has_pep668_fix": "--break-system-packages" in script,
        "remote_script_has_vllm_bf16_overlay": (
            "--dtype bfloat16" in script and "merge_dense_overlay.py" in script
            if args.mode == "rlvr"
            else True
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ephemeral RunPod 1x H200 controller with hard $35 cap & pod-ID isolation."
    )
    ap.add_argument("--mode", required=True, choices=("smoke", "sft", "rlvr"), help="Execution mode")
    ap.add_argument("--round", type=int, default=1, choices=(1, 2, 3), help="RLVR round (for --mode rlvr)")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="HF model ID")
    ap.add_argument("--gpu-id", default=DEFAULT_GPU_ID, help=f"RunPod GPU type ID (default: {DEFAULT_GPU_ID})")
    ap.add_argument("--image", default=DEFAULT_IMAGE, help="Container image")
    ap.add_argument("--community-cloud", action="store_true", help="Use Community Cloud instead of Secure Cloud")
    ap.add_argument("--volume-gb", type=int, default=220, help="Ephemeral workspace volume GB (default: 220)")
    ap.add_argument("--container-disk-gb", type=int, default=50, help="Container disk GB (default: 50)")
    ap.add_argument("--network-volume-id", default=None, help="Optional persistent RunPod network volume ID")
    ap.add_argument("--datacenter-id", default=None, help="Optional RunPod datacenter ID (e.g. EU-FR-1)")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Hard cumulative RunPod USD cap (default: 35.0)")
    ap.add_argument("--balance-buffer-usd", type=float, default=DEFAULT_BALANCE_BUFFER_USD, help="Min account buffer USD")
    ap.add_argument("--max-minutes", type=int, default=0, help="Hard wall-clock watchdog minutes (0=mode default)")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha")
    ap.add_argument("--sft-steps", type=int, default=40, help="Stage-1 SFT steps")
    ap.add_argument("--rlvr-steps", type=int, default=45, help="Stage-2 RLVR steps per round")
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[2], help="Local Extensa repo dir")
    ap.add_argument("--data-dir", type=Path, default=None, help="Local dataset dir to upload to /workspace/data")
    ap.add_argument("--download-dir", type=Path, default=Path("/tmp/m5_h200_artifacts"), help="Local artifact destination")
    ap.add_argument("--state-file", type=Path, default=Path("/tmp/.m5_h200_owned_pod.json"), help="Owned pod ID state file")
    ap.add_argument("--ledger-file", type=Path, default=Path("/tmp/.m5_h200_spend_ledger.json"), help="Cumulative USD ledger")
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE, help="Path to RunPod API key file")
    ap.add_argument("--ssh-pub-file", type=Path, default=DEFAULT_SSH_PUB_FILE, help="SSH public key to inject")
    ap.add_argument("--ssh-key-file", type=Path, default=DEFAULT_SSH_KEY_FILE, help="SSH private key")
    ap.add_argument("--dry-run", action="store_true", help="Validate budget/guardrails & print plan ($0, zero API calls)")
    ap.add_argument("--dry-run-balance", type=float, default=45.0, help="Simulated balance USD for --dry-run")
    ap.add_argument("--dry-run-rate", type=float, default=DEFAULT_RATE_USD_PER_HR, help="Simulated $/hr for --dry-run")
    args = ap.parse_args(argv)

    if args.max_usd <= 0.0 or args.max_usd > 40.0:
        raise SystemExit(f"Refusing unsafe --max-usd={args.max_usd} (hard sprint cap <= $40.00)")

    if args.dry_run:
        plan = build_dry_run_plan(args)
        print(json.dumps(plan, indent=2, sort_keys=True))
        if not plan["budget_decision"]["allowed"]:
            return 2
        return 0

    guard = OwnedPodGuard(args.state_file)
    existing_owned = guard.read_owned_pod_id()
    if existing_owned is not None:
        raise SystemExit(
            f"Refusing to launch while previously owned pod {existing_owned!r} is still recorded in {args.state_file}"
        )

    api_key = load_runpod_api_key(args.key_file)
    live_balance, live_rate, stock = query_account_and_h200_rate(
        api_key, gpu_id=args.gpu_id, secure_cloud=not args.community_cloud
    )
    ledger = read_spend_ledger(args.ledger_file)
    cum_spent = float(ledger.get("cumulative_spent_usd", 0.0))
    req_min = args.max_minutes or MODE_DEFAULT_MINUTES[args.mode]

    decision = evaluate_budget_guard(
        live_balance_usd=live_balance,
        cumulative_spent_usd=cum_spent,
        max_usd=args.max_usd,
        requested_minutes=req_min,
        rate_usd_per_hr=live_rate,
        balance_buffer_usd=args.balance_buffer_usd,
    )
    if not decision.allowed:
        raise BudgetGuardError(decision.reason)

    ssh_pub_key = args.ssh_pub_file.read_text(encoding="utf-8").strip() if args.ssh_pub_file.is_file() else None
    pod_name = f"extensa-m5-{args.mode}" + (f"-r{args.round}" if args.mode == "rlvr" else "")
    pod = deploy_h200_pod(
        api_key,
        pod_name=pod_name,
        gpu_id=args.gpu_id,
        image=args.image,
        volume_gb=args.volume_gb,
        container_disk_gb=args.container_disk_gb,
        secure_cloud=not args.community_cloud,
        ssh_pub_key=ssh_pub_key,
        network_volume_id=args.network_volume_id,
        datacenter_id=args.datacenter_id,
    )
    pod_id = str(pod["id"])
    t_start = time.monotonic()
    guard.register_owned_pod(
        pod_id,
        {
            "name": pod_name,
            "mode": args.mode,
            "rate_usd_per_hr": live_rate,
            "stock": stock,
            "max_minutes": decision.effective_max_minutes,
        },
    )

    def _handle_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    status = "failed"
    ssh_host: str | None = None
    ssh_port: int | None = None

    try:
        ssh_host, ssh_port = wait_for_pod_ssh(api_key, pod_id)
        ssh_opts = [
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
        ]
        if args.ssh_key_file.is_file():
            ssh_opts = ["-i", str(args.ssh_key_file), *ssh_opts]
        ssh_base = ["ssh", *ssh_opts, "-p", str(ssh_port), f"root@{ssh_host}"]
        rsync_ssh = f"ssh {' '.join(ssh_opts)} -p {ssh_port}"
        rsync_flags = ["rsync", "-rlDz", "--no-owner", "--no-group", "--no-perms", "-e", rsync_ssh]

        subprocess.run([*ssh_base, "mkdir -p /workspace/extensa/tools /workspace/data /workspace/out"], check=True)
        subprocess.run([*rsync_flags, f"{args.repo_dir}/tools/", f"root@{ssh_host}:/workspace/extensa/tools/"], check=True)
        if args.data_dir and args.data_dir.is_dir():
            subprocess.run([*rsync_flags, f"{args.data_dir}/", f"root@{ssh_host}:/workspace/data/"], check=True)
        remote_script = render_remote_script(
            mode=args.mode,
            round_id=args.round,
            max_minutes=decision.effective_max_minutes,
            model_id=args.model,
            rank=args.rank,
            alpha=args.alpha,
            sft_steps=args.sft_steps,
            rlvr_steps=args.rlvr_steps,
        )
        subprocess.run(
            [*ssh_base, "bash -s"],
            input=remote_script,
            text=True,
            check=True,
            timeout=decision.effective_max_minutes * 60 + 180,
        )
        status = "ok"
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if ssh_host and ssh_port:
            args.download_dir.mkdir(parents=True, exist_ok=True)
            ssh_opts_dl = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
            if args.ssh_key_file.is_file():
                ssh_opts_dl = ["-i", str(args.ssh_key_file), *ssh_opts_dl]
            subprocess.run(
                [
                    "rsync", "-rlDz", "--no-owner", "--no-group", "--no-perms",
                    "-e", f"ssh {' '.join(ssh_opts_dl)} -p {ssh_port}",
                    f"root@{ssh_host}:/workspace/out/",
                    f"{args.download_dir}/",
                ],
                check=False,
            )
        elapsed_s = time.monotonic() - t_start
        terminate_owned_pod(api_key, guard, pod_id)
        record_run_spend(
            args.ledger_file,
            pod_id=pod_id,
            mode=args.mode,
            round_id=args.round if args.mode == "rlvr" else None,
            elapsed_s=elapsed_s,
            rate_usd_per_hr=live_rate,
            status=status,
        )
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
