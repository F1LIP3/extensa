"""Offline by default. Live mode needs a warm volume (/workspace/model/.complete,
input/{native,smoke,tasks}.jsonl), a prebuilt image with the integrated checkout
as working directory, runpodctl and SSH. --evaluator is a trusted executable
on the pod taking MODEL ADAPTER OUTPUT_DIR and producing coding.jsonl, aime.json,
bfcl.json and canary.args. canary.args holds one measured full_ship gate argument
or value per line and must carry --canary-24-passed-per-seed with one non-negative
integer count per seed (>= 2 seeds), --canary-original-passed, --tamper-count,
--invalid-tool-base and --invalid-tool-cand; any other token aborts the verdict
step with exit 2.
"""
import argparse
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from .runpod_h200_runner import gql, load_runpod_api_key
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from runpod_h200_runner import gql, load_runpod_api_key

TIERS = {
    "tier1b": ("NVIDIA H200", 1, 24),
    "tier2_h200": ("NVIDIA H200", 4, 96),
    "tier2_pro6000": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, 128),
    "tier2": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, 128),
    "tier3_b200": ("NVIDIA B200", 4, 120),
    "tier3": ("NVIDIA B200", 4, 120),
}
TIER_VRAM_GB = {
    "tier1b": 141,
    "tier2_h200": 141,
    "tier2_pro6000": 96,
    "tier2": 96,
    "tier3_b200": 180,
    "tier3": 180,
}
TIER_MAX_HOURLY = {
    "tier1b": 7.0,
    "tier2_h200": 22.0,
    "tier2_pro6000": 12.0,
    "tier2": 12.0,
    "tier3_b200": 40.0,
    "tier3": 40.0,
}
DEFAULT_TIER = "tier2_h200"
DEFAULT_ROUNDS = 3
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
ACCOUNT = "query { myself { clientBalance activePods: pods { id name desiredStatus } } }"
DEPLOY = """mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) { id costPerHr vcpuCount }
}"""
STATUS = """query($podId: String!) {
  pod(input: {podId: $podId}) { runtime { ports { ip isIpPublic privatePort publicPort } } }
}"""
TERMINATE = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"

# Allowlist for the measured gate arguments the pod-side evaluator may append to
# the eval_ship_gate_v2 verdict command (canary.args). Flags are limited to the
# fail-closed hygiene and per-seed canary counts the full_ship gate requires;
# values are non-negative integers only, so a pod-side file cannot inject extra
# CLI flags, paths or shell metacharacters. Keep in sync with the bash regex
# interpolated into render_script below.
MEASURED_ARG_PATTERN = r"^(--canary-[a-z0-9-]+|--tamper-count|--invalid-tool-[a-z]+|[0-9]+)$"
MEASURED_ARG = re.compile(MEASURED_ARG_PATTERN)


def plan(
    tier=DEFAULT_TIER,
    image="extensa-training:local",
    network_volume_id=None,
    minutes=95,
    max_hourly=None,
    evaluator="/workspace/input/evaluate",
    allow_gdp="auto",
    hf_secret=False,
    rounds=DEFAULT_ROUNDS,
    run_id=None,
    replay_jsonl=None,
    sandbox_venv=None,
    allow_container_subproc_fallback=False,
):
    gpu, count, cpus = TIERS[tier]
    vram_gb = TIER_VRAM_GB[tier]
    if max_hourly is None:
        max_hourly = TIER_MAX_HOURLY[tier]
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 1 <= rounds <= 3:
        raise ValueError("rounds must be an integer in 1..3")
    if run_id is not None and not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"invalid run_id {run_id!r}: must match {RUN_ID_RE.pattern}")
    hard = minutes * 60
    soft = hard - 900
    phases = {"boot": 600, "model": 900, "smoke": 180}
    if soft <= sum(phases.values()) or not math.isfinite(max_hourly) or not 0 < max_hourly <= 90:
        raise ValueError("need >43 minutes and positive hourly ceiling <= $90")
    # Legacy GraphQL minVcpuCount is sent conservatively as the pod total.
    # Do not silently divide it by gpuCount or relax the runtime pod floor.
    spec = {
        "name": "extensa-lora-" + uuid.uuid4().hex,
        "gpuTypeId": gpu,
        "gpuCount": count,
        "minVcpuCount": cpus,
        "cloudType": "SECURE",
        "imageName": image,
        "containerDiskInGb": 80,
        "ports": "22/tcp",
        "startSsh": True,
        "supportPublicIp": True,
        "volumeMountPath": "/workspace",
    }
    if hf_secret:
        spec["env"] = [{"key": "HF_TOKEN", "value": "{{ RUNPOD_SECRET_hf }}"}]
    if network_volume_id:
        spec["networkVolumeId"] = network_volume_id
    else:
        spec["volumeInGb"] = 300
    commands = pipeline(
        allow_gdp,
        evaluator,
        gpu_count=count,
        vram_gb=vram_gb,
        rounds=rounds,
        cpus=cpus,
        replay_jsonl=replay_jsonl,
        sandbox_venv=sandbox_venv,
        allow_container_subproc_fallback=allow_container_subproc_fallback,
    )
    return {
        "payload": {"query": DEPLOY, "variables": {"input": spec}},
        "preflight": ACCOUNT,
        "tier": tier,
        "vram_gb": vram_gb,
        "rounds": rounds,
        "run_id": run_id,
        "max_hourly": max_hourly,
        **phases,
        "phase_caps_usd": {key: math.ceil(max_hourly * seconds / 36) / 100 for key, seconds in phases.items()},
        "argv": commands,
        "soft": soft,
        "hard": hard,
        "command": render_script(
            cpus,
            count,
            commands,
            rounds=rounds,
            run_id=run_id,
            sandbox_venv=sandbox_venv,
            allow_container_subproc_fallback=allow_container_subproc_fallback,
        ),
    }


def pipeline(
    allow_gdp,
    evaluator,
    *,
    gpu_count=1,
    vram_gb=141,
    rounds=DEFAULT_ROUNDS,
    cpus=24,
    replay_jsonl=None,
    sandbox_venv=None,
    allow_container_subproc_fallback=False,
):
    from tools.lora_train.gdp_parity_gate import ADAPTER_SPEC

    if not 1 <= int(rounds) <= 3:
        raise ValueError(f"rounds must be in 1..3, got {rounds}")
    root = "tools/lora_train/"
    model = "/workspace/model"
    inputs = "/workspace/input/"
    ranks = ["--rank", str(ADAPTER_SPEC["r"]), "--alpha", str(ADAPTER_SPEC["lora_alpha"])]
    low_vram_guard = int(vram_gb) <= 100

    def cli(script, *args):
        return ["python", "-u", root + script + ".py", *args]

    sft_extra = ["--max-seq-len", "32768"] if low_vram_guard else []
    rlvr_extra = ["--micro-batch-size", "1", "--grad-accum", "16"] if low_vram_guard else []
    if replay_jsonl:
        rlvr_extra = [*rlvr_extra, "--replay-jsonl", str(replay_jsonl)]
    rollout_extra = []
    if sandbox_venv:
        rollout_extra.extend(["--sandbox-venv", str(sandbox_venv)])
    if allow_container_subproc_fallback:
        rollout_extra.append("--allow-container-subproc-fallback")

    commands = [
        cli("gdp_parity_gate", "--model", model, "--allow-gdp", allow_gdp,
            "--smoke-record", inputs + "smoke.jsonl", "--plan-out", "adapter-plan.json"),
        cli("run_unsloth_sft", "--model", model, "--dataset", inputs + "native.jsonl",
            "--out-dir", "stage-a", *sft_extra, *ranks),
    ]

    for round_id in range(1, int(rounds) + 1):
        prev_adapter = "stage-a/unsloth_raw" if round_id == 1 else f"round-{round_id - 1}/peft_lora"
        rollouts_dir = f"rollouts-r{round_id}"
        round_dir = f"round-{round_id}"
        if int(gpu_count) > 1:
            rollout_cmd = cli(
                "sharded_rollout_runner",
                "--gpu-count", str(gpu_count),
                "--total-workers", str(cpus),
                "--backend", "live",
                "--model", model,
                "--adapter", prev_adapter,
                "--tasks", inputs + "tasks.jsonl",
                "--output", rollouts_dir,
                "--max-tokens", "16384",
                "--lora-scale", "1.0",
                *rollout_extra,
            )
        else:
            rollout_cmd = cli(
                "batched_rollout_engine",
                "--backend", "live",
                "--model", model,
                "--adapter", prev_adapter,
                "--tasks", inputs + "tasks.jsonl",
                "--output", rollouts_dir,
                "--max-tokens", "16384",
                "--lora-scale", "1.0",
                *rollout_extra,
            )
        rlvr_cmd = cli(
            "run_rlvr_round",
            "--round-id", str(round_id),
            "--model", model,
            "--rollouts-dir", rollouts_dir,
            "--init-adapter", prev_adapter,
            "--init-lora-scale", "1.0",
            "--out-dir", round_dir,
            *rlvr_extra,
            *ranks,
        )
        commands.extend([rollout_cmd, rlvr_cmd])

    final_round = f"round-{int(rounds)}"
    commands.extend([
        cli(
            "merge_dense_overlay",
            "--base-model-dir", model,
            "--adapter-dir", f"{final_round}/extensa_lora",
            "--out-dir", f"merged-{final_round}",
            "--lora-scale", "1.0",
        ),
        [evaluator, model, f"{final_round}/extensa_lora", "eval"],
        cli("eval_ship_gate_v2", "--gate", "full_ship", "--scale", "1.0",
            "--coding-results", "eval/coding.jsonl", "--aime", "eval/aime.json",
            "--bfcl", "eval/bfcl.json", "--json-out", "eval/verdict.json"),
    ])
    return commands


def render_script(
    cpus,
    count,
    commands,
    *,
    rounds=DEFAULT_ROUNDS,
    run_id=None,
    sandbox_venv=None,
    allow_container_subproc_fallback=False,
):
    def render(argv):
        if argv[0] == "python":
            return 'python -u "$REPO"/' + shlex.join(argv[2:])
        return shlex.join(argv)

    expected_len = 2 + 2 * int(rounds) + 3
    if len(commands) != expected_len:
        raise ValueError(f"Expected {expected_len} pipeline commands for rounds={rounds}, got {len(commands)}")

    gdp = render(commands[0])
    sft = render(commands[1])
    round_pairs = []
    for idx in range(int(rounds)):
        r_num = idx + 1
        rollout_argv = commands[2 + 2 * idx]
        rlvr_argv = commands[2 + 2 * idx + 1]
        round_pairs.append((r_num, rollout_argv, render(rollout_argv), render(rlvr_argv)))
    merge = render(commands[-3])
    evaluate_cmd = commands[-2]
    evaluate = render(evaluate_cmd)
    verdict = render(commands[-1])

    final_round = f"round-{int(rounds)}"
    run_dir_expr = shlex.quote(f"/workspace/results/{run_id}") if run_id else '"/workspace/results/$RUNPOD_POD_ID"'
    sandbox_check_argv = ["python", "-u", "tools/lora_train/async_sandbox_runner.py", "--self-test"]
    if sandbox_venv:
        sandbox_check_argv.extend(["--sandbox-venv", str(sandbox_venv)])
    if allow_container_subproc_fallback:
        sandbox_check_argv.append("--allow-container-subproc-fallback")
    sandbox_check = render(sandbox_check_argv)

    round_blocks = []
    for r_num, rollout_argv, rollout_str, rlvr_str in round_pairs:
        is_sharded = len(rollout_argv) >= 3 and rollout_argv[2].endswith("sharded_rollout_runner.py")
        rollout_exec = rollout_str if is_sharded else f"CUDA_VISIBLE_DEVICES=0 {rollout_str}"
        round_blocks.append(
            f"""if [ ! -f .done.rollouts-r{r_num} ]; then
    {rollout_exec}
    touch .done.rollouts-r{r_num}
fi
echo EXTENSA_SYNC
if [ ! -f .done.round-{r_num} ] || [ ! -f round-{r_num}/peft_lora/adapter_config.json ] || [ ! -f round-{r_num}/extensa_lora/adapter_model.safetensors ]; then
    CUDA_VISIBLE_DEVICES=0 {rlvr_str} "${{GDP_ARGS[@]}}"
    touch .done.round-{r_num}
fi
echo EXTENSA_SYNC"""
        )
    rounds_script = "\n".join(round_blocks)

    return f"""set -euo pipefail
command -v runpodctl >/dev/null
nohup bash -c 'sleep "$HARD"; runpodctl remove pod "$RUNPOD_POD_ID"' </dev/null >/tmp/extensa-guard.log 2>&1 &
echo EXTENSA_BOOT_OK
test "$RUNPOD_CPU_COUNT" -ge {cpus}
test "$(nproc)" -ge {cpus}
test "$RUNPOD_GPU_COUNT" -eq {count}
export UNSLOTH_ALLOW_CUDNN_SDPA_D256=0 UNSLOTH_MXFP4_KEEP_PACKED=1
export UNSLOTH_NEMOCHONK_CACHE=/workspace/unsloth_nemochonk_cache
export HF_HOME=/workspace/hf REPO="$PWD" PYTHONPATH="$PWD"
mkdir -p "$UNSLOTH_NEMOCHONK_CACHE" "$HF_HOME"
AVAIL_GB=$(df -BG --output=avail /workspace | tail -n1 | tr -dc '0-9')
test "${{AVAIL_GB:-0}}" -ge 100
test -f /workspace/model/.complete
test -x {shlex.quote(evaluate_cmd[0])}
for f in /workspace/input/{{smoke,native,tasks}}.jsonl; do test -s "$f"; done
RUN_DIR={run_dir_expr}
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"
export EXTENSA_ADAPTER_PLAN="$PWD/adapter-plan.json"
exec timeout --signal=TERM --kill-after=840s "$SOFT_SECONDS" bash -seuo pipefail <<'RUN'
if [ -f .done.gdp ] && [ -s adapter-plan.json ]; then
    echo EXTENSA_MODEL_READY
else
    CUDA_VISIBLE_DEVICES=0 {gdp}
    touch .done.gdp
fi
{sandbox_check}
echo EXTENSA_SMOKE_OK
GDP_ARGS=()
if python -c 'import json,sys; sys.exit(0 if json.load(open("adapter-plan.json"))["layouts"] else 1)'; then
    GDP_ARGS=(--allow-gdp --gdp-branch "$(python -c 'import json; print(json.load(open("adapter-plan.json"))["layouts"][0]["branch"])')")
fi
if [ ! -f .done.stage-a ] || [ ! -f stage-a/unsloth_raw/adapter_config.json ] || [ ! -f stage-a/extensa_lora/adapter_model.safetensors ]; then
    CUDA_VISIBLE_DEVICES=0 {sft} "${{GDP_ARGS[@]}}"
    touch .done.stage-a
fi
echo EXTENSA_SYNC
{rounds_script}
if [ ! -f .done.merge ] || [ ! -d merged-{final_round} ]; then
    CUDA_VISIBLE_DEVICES=0 {merge}
    touch .done.merge
fi
echo EXTENSA_SYNC
if [ ! -f .done.eval ] || [ ! -s eval/canary.args ]; then
    {evaluate}
    touch .done.eval
fi
mapfile -t measured <eval/canary.args
for arg in "${{measured[@]}}"; do
    [[ "$arg" =~ {MEASURED_ARG_PATTERN} ]] || exit 2
done
{verdict} "${{measured[@]}}"
touch .done.verdict
RUN
"""


def active(account):
    return {p["id"] for p in account["activePods"] if p["desiredStatus"] != "TERMINATED"}


LEDGER = Path.home() / ".local/state/extensa/orphan-pods.jsonl"
LOCAL_RUNS_DIR = Path.home() / ".local/state/extensa/runs"
API_ERRORS = (OSError, RuntimeError, ValueError, LookupError, TypeError)


def retries():
    """Always give eventual consistency at least three minutes, even with fast failures."""
    elapsed, delay = 0, 1
    yield
    while elapsed < 180:
        wait = min(delay, 180 - elapsed)
        time.sleep(wait)
        elapsed += wait
        delay = min(30, delay * 2)
        yield


def orphan(name, pod_id):
    command = ("runpodctl remove pod " + shlex.quote(pod_id) if pod_id
               else f"runpodctl get pod  # find {name}, then runpodctl remove pod <ID>")
    print(f"URGENT: possible billed pod {name}. Run {command}", file=sys.stderr)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as out:
        print(json.dumps({"name": name, "pod_id": pod_id}), file=out)
    raise RuntimeError(f"unverified termination, see {LEDGER}")


def terminate(api, pod_id, name=None):
    for _ in retries():
        try:
            api(TERMINATE, {"input": {"podId": pod_id}})
        except API_ERRORS:
            pass  # The reply may have been lost. Verify independently.
        try:
            if pod_id not in active(api(ACCOUNT, {})["myself"]):
                return
        except API_ERRORS:
            continue
    orphan(name, pod_id)


def reconcile(api, name):
    for _ in retries():
        try:
            pods = api(ACCOUNT, {})["myself"]["activePods"]
            matches = [p for p in pods if p["name"] == name]
        except API_ERRORS:
            continue
        if len(matches) == 1:
            terminate(api, matches[0]["id"], name)
            return
    orphan(name, None)


def sync(directory, pod_id, ssh=None, logs_only=False, results_subdir=None):
    remote_id = results_subdir or pod_id
    if ssh and not logs_only:
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--partial",
                "-e",
                shlex.join(ssh[:-1]),
                f"{ssh[-1]}:/workspace/results/{remote_id}/",
                str(directory),
            ],
            check=True,
        )
    source = str(directory / "run.log") if logs_only else str(directory) + "/"
    # P0-4: never invoke SSH-to-localhost when EXTENSA_SYNC_HOST is unset/empty!
    sync_host = os.environ.get("EXTENSA_SYNC_HOST", "").strip()
    if sync_host and sync_host != "localhost":
        dest = f"{sync_host}:extensa-runs/{remote_id}/"
    else:
        local_dest = Path.home() / "extensa-runs" / remote_id
        local_dest.mkdir(parents=True, exist_ok=True)
        dest = str(local_dest) + "/"
    subprocess.run(
        ["rsync", "-rt", "--mkpath", "--exclude=/known_hosts", source, dest],
        check=True,
        timeout=6 if logs_only else None,
    )


def run_remote(api, pod_id, job, start, directory):
    while True:
        pod = api(STATUS, {"podId": pod_id})["pod"]
        ports = (pod.get("runtime") or {}).get("ports") or []
        port = next((p for p in ports if p["privatePort"] == 22 and p["isIpPublic"]), None)
        if port:
            break
        time.sleep(2)
    ssh = [
        "ssh",
        "-oBatchMode=yes",
        "-oConnectTimeout=5",
        "-oStrictHostKeyChecking=accept-new",
        f"-oUserKnownHostsFile={directory / 'known_hosts'}",
        "-p",
        str(port["publicPort"]),
        "root@" + port["ip"],
    ]
    while subprocess.run([*ssh, "true"], timeout=10, check=False).returncode:
        time.sleep(3)
    remaining = int(start + job["soft"] - time.monotonic())
    command = [*ssh, f"HARD={remaining + 900} SOFT_SECONDS={remaining} bash -s"]
    with (directory / "run.log").open("w", buffering=1) as log:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        phase = "boot"
        try:
            proc.stdin.write(job["command"])
            proc.stdin.close()
            for line in proc.stdout:
                log.write(line)
                event = line.strip()
                if phase == "boot" and event == "EXTENSA_BOOT_OK":
                    phase = "model"
                    signal.setitimer(signal.ITIMER_REAL, job[phase])
                elif phase == "model" and event == "EXTENSA_MODEL_READY":
                    phase = "smoke"
                    signal.setitimer(signal.ITIMER_REAL, job[phase])
                elif phase == "smoke" and event == "EXTENSA_SMOKE_OK":
                    phase = "train"
                    signal.setitimer(signal.ITIMER_REAL, max(0.001, start + job["hard"] - time.monotonic()))
                elif event == "EXTENSA_SYNC" and phase == "train":
                    if job.get("run_id"):
                        sync(directory, pod_id, ssh, results_subdir=job["run_id"])
                    else:
                        sync(directory, pod_id, ssh)
            status = proc.wait()
            if phase == "train":
                if job.get("run_id"):
                    sync(directory, pod_id, ssh, results_subdir=job["run_id"])
                else:
                    sync(directory, pod_id, ssh)
            if phase != "train" or status not in (0, 124):
                raise RuntimeError(f"pod command failed ({status})")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


class NoCapacity(RuntimeError):
    """Explicit placement rejection, no pod was created."""


def launch(job, api, runner=run_remote):
    account = api(ACCOUNT, {})["myself"]
    balance = float(account["clientBalance"])
    if active(account) or not math.isfinite(balance) or balance < job["max_hourly"] * job["hard"] / 3600 + 2:
        raise RuntimeError("active pods or insufficient balance")
    payload = job["payload"]
    spec = payload["variables"]["input"]
    name = spec["name"]

    def abort(*_):
        raise TimeoutError("interrupted or guard deadline reached")

    start = time.monotonic()
    previous_term = signal.signal(signal.SIGTERM, abort)
    try:
        pod = api(payload["query"], payload["variables"])["podFindAndDeployOnDemand"]
        if pod is None:
            raise NoCapacity(f"No capacity for {spec['gpuCount']} GPUs with {spec['minVcpuCount']} total vCPUs")
        pod_id = pod["id"]
        if not pod_id:
            raise RuntimeError("empty deployment id")
    except NoCapacity:
        raise
    except BaseException:
        # Never retry a create mutation, even when the response is lost.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        previous_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            reconcile(api, name)
        finally:
            signal.signal(signal.SIGINT, previous_int)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_term)

    old = {}
    try:
        for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.signal(sig, abort)
        if int(pod["vcpuCount"]) < payload["variables"]["input"]["minVcpuCount"]:
            raise RuntimeError("insufficient vCPU allocation")
        if not 0 < float(pod["costPerHr"]) <= job["max_hourly"]:
            raise RuntimeError("hourly ceiling exceeded")
        remaining = start + job["boot"] - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("deployment exhausted boot budget")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        # P0-4: store run.log and synced artifacts in a persistent local directory (never wiped on error!).
        directory = LOCAL_RUNS_DIR / (job.get("run_id") or pod_id)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            runner(api, pod_id, job, start, directory)
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if (directory / "run.log").exists() and time.monotonic() < start + job["hard"] - 6:
                try:
                    if job.get("run_id"):
                        sync(directory, pod_id, logs_only=True, results_subdir=job["run_id"])
                    else:
                        sync(directory, pod_id, logs_only=True)
                except Exception as sync_exc:
                    print(f"WARN: logs_only sync failed (local log preserved at {directory / 'run.log'}): {sync_exc}",
                          file=sys.stderr)
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            terminate(api, pod_id, name)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=TIERS, default=DEFAULT_TIER)
    parser.add_argument("--network-volume-id")
    parser.add_argument("--image")
    parser.add_argument("--evaluator", default="/workspace/input/evaluate")
    parser.add_argument("--hf-secret", action="store_true", help="inject RunPod secret reference hf")
    parser.add_argument("--minutes", type=int, default=95)
    parser.add_argument("--max-hourly", type=float)
    parser.add_argument("--allow-gdp", choices=("on", "off", "auto"), default="auto")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, choices=(1, 2, 3),
                        help="Number of Stage-B online RLVR rounds (default: 3)")
    parser.add_argument("--run-id", default=None,
                        help="Stable results directory name under /workspace/results/ for cross-pod resume")
    parser.add_argument("--replay-jsonl", default=None,
                        help="Optional high-effort math retention JSONL forwarded to run_rlvr_round.py")
    parser.add_argument("--sandbox-venv", default=None,
                        help="Dedicated read-only pytest venv path forwarded to sandbox self-test and rollouts")
    parser.add_argument("--allow-container-subproc-fallback", action="store_true",
                        help="Permit explicit container-safe prlimit fallback when bwrap userns is unavailable")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and (not args.image or not args.network_volume_id):
        parser.error("--execute requires a prebuilt --image and warm --network-volume-id")
    job = plan(
        args.tier,
        args.image or "extensa-training:local",
        args.network_volume_id,
        args.minutes,
        args.max_hourly,
        args.evaluator,
        args.allow_gdp,
        args.hf_secret,
        rounds=args.rounds,
        run_id=args.run_id,
        replay_jsonl=args.replay_jsonl,
        sandbox_venv=args.sandbox_venv,
        allow_container_subproc_fallback=args.allow_container_subproc_fallback,
    )
    if not args.execute:
        print(json.dumps(job, indent=2))
        return
    key = load_runpod_api_key()

    def api(query, variables):
        try:
            return gql(key, query, variables, timeout_s=90 if query == DEPLOY else 10)
        except API_ERRORS as exc:
            if query == DEPLOY and any(msg in str(exc).lower() for msg in
                                        ("no capacity", "no instances", "no longer available", "no available pods")):
                raise NoCapacity("No capacity for requested GPU and total vCPU floor. Try another location.") from None
            raise RuntimeError("RunPod request failed") from None

    launch(job, api)


if __name__ == "__main__":
    main()
