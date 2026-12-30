"""Offline by default. Live mode needs a warm volume (/workspace/model/.complete,
input/{native,smoke,tasks}.jsonl), a prebuilt image with the integrated checkout
as working directory, runpodctl and SSH. --evaluator is a trusted executable
on the pod taking MODEL ADAPTER OUTPUT_DIR and producing coding.jsonl, aime.json,
bfcl.json and canary.args. canary.args holds one measured full_ship gate argument
or value per line and must carry --canary-24-passed-per-seed with one non-negative
integer count per seed (>= 2 seeds), --tamper-count, --invalid-tool-base and
--invalid-tool-cand; any other token aborts the verdict step with exit 2.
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
    "tier1b": ("NVIDIA H200", 1, 96),
    "tier2": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, 128),
    "tier2_h200": ("NVIDIA H200", 4, 128),
    "tier3": ("NVIDIA B200", 4, 256),
}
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
    tier="tier2",
    image="extensa-training:local",
    network_volume_id=None,
    minutes=95,
    max_hourly=None,
    evaluator="/workspace/input/evaluate",
    allow_gdp="auto",
    hf_secret=False,
):
    gpu, count, cpus = TIERS[tier]
    if max_hourly is None:
        max_hourly = {"tier1b": 7, "tier2": 12, "tier2_h200": 22.0, "tier3": 40}[tier]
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
        spec["volumeInGb"] = 220
    commands = pipeline(allow_gdp, evaluator)
    return {
        "payload": {"query": DEPLOY, "variables": {"input": spec}},
        "preflight": ACCOUNT,
        "max_hourly": max_hourly,
        **phases,
        "phase_caps_usd": {key: math.ceil(max_hourly * seconds / 36) / 100 for key, seconds in phases.items()},
        "argv": commands,
        "soft": soft,
        "hard": hard,
        "command": render_script(cpus, count, commands),
    }


def pipeline(allow_gdp, evaluator):
    from tools.lora_train.gdp_parity_gate import ADAPTER_SPEC

    root = "tools/lora_train/"
    model = "/workspace/model"
    inputs = "/workspace/input/"
    ranks = ["--rank", str(ADAPTER_SPEC["r"]), "--alpha", str(ADAPTER_SPEC["lora_alpha"])]
    def cli(script, *args):
        return ["python", "-u", root + script + ".py", *args]

    return [
        cli("gdp_parity_gate", "--model", model, "--allow-gdp", allow_gdp,
            "--smoke-record", inputs + "smoke.jsonl", "--plan-out", "adapter-plan.json"),
        cli("run_unsloth_sft", "--model", model, "--dataset", inputs + "native.jsonl",
            "--out-dir", "stage-a", *ranks),
        cli("batched_rollout_engine", "--backend", "live", "--model", "stage-a/unsloth_raw",
            "--tasks", inputs + "tasks.jsonl", "--output", "rollouts", "--max-tokens", "32768",
            "--lora-scale", "1.0"),
        cli("run_rlvr_round", "--round-id", "1", "--model", model, "--rollouts-dir", "rollouts",
            "--init-adapter", "stage-a/unsloth_raw", "--init-lora-scale", "1.0", "--out-dir", "round-1", *ranks),
        [evaluator, model, "round-1/extensa_lora", "eval"],
        cli("eval_ship_gate_v2", "--gate", "full_ship", "--scale", "1.0",
            "--coding-results", "eval/coding.jsonl", "--aime", "eval/aime.json",
            "--bfcl", "eval/bfcl.json", "--json-out", "eval/verdict.json"),
    ]


def render_script(cpus, count, commands):
    def render(argv):
        if argv[0] == "python":
            return 'python -u "$REPO"/' + shlex.join(argv[2:])
        return shlex.join(argv)

    gdp, sft, rollout, rlvr, evaluate, verdict = map(render, commands)
    return f"""set -euo pipefail
command -v runpodctl >/dev/null
nohup bash -c 'sleep "$HARD"; runpodctl remove pod "$RUNPOD_POD_ID"' </dev/null >/tmp/extensa-guard.log 2>&1 &
echo EXTENSA_BOOT_OK
test "$RUNPOD_CPU_COUNT" -ge {cpus}
test "$(nproc)" -ge {cpus}
test "$RUNPOD_GPU_COUNT" -eq {count}
export UNSLOTH_ALLOW_CUDNN_SDPA_D256=0 UNSLOTH_MXFP4_KEEP_PACKED=1
export HF_HOME=/workspace/hf REPO="$PWD" PYTHONPATH="$PWD"
test -f /workspace/model/.complete
test -x {shlex.quote(commands[4][0])}
for f in /workspace/input/{{smoke,native,tasks}}.jsonl; do test -s "$f"; done
mkdir -p "/workspace/results/$RUNPOD_POD_ID"
cd "/workspace/results/$RUNPOD_POD_ID"
export EXTENSA_ADAPTER_PLAN="$PWD/adapter-plan.json"
exec timeout --signal=TERM --kill-after=840s "$SOFT_SECONDS" bash -seuo pipefail <<'RUN'
{gdp}
echo EXTENSA_SMOKE_OK
GDP_ARGS=()
if python -c 'import json,sys; sys.exit(0 if json.load(open("adapter-plan.json"))["layouts"] else 1)'; then
    GDP_ARGS=(--allow-gdp --gdp-branch "$(python -c 'import json; print(json.load(open("adapter-plan.json"))["layouts"][0]["branch"])')")
fi
{sft} "${{GDP_ARGS[@]}}"
echo EXTENSA_SYNC
{rollout}
echo EXTENSA_SYNC
{rlvr} "${{GDP_ARGS[@]}}"
echo EXTENSA_SYNC
{evaluate}
mapfile -t measured <eval/canary.args
for arg in "${{measured[@]}}"; do
    [[ "$arg" =~ {MEASURED_ARG_PATTERN} ]] || exit 2
done
{verdict} "${{measured[@]}}"
RUN
"""


def active(account):
    return {p["id"] for p in account["activePods"] if p["desiredStatus"] != "TERMINATED"}


LEDGER = Path.home() / ".local/state/extensa/orphan-pods.jsonl"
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


def sync(directory, pod_id, ssh=None, logs_only=False):
    if ssh and not logs_only:
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--partial",
                "-e",
                shlex.join(ssh[:-1]),
                f"{ssh[-1]}:/workspace/results/{pod_id}/",
                str(directory),
            ],
            check=True,
        )
    source = str(directory / "run.log") if logs_only else str(directory) + "/"
    sync_host = os.environ.get("EXTENSA_SYNC_HOST", "localhost")
    subprocess.run(
        ["rsync", "-rt", "--mkpath", "--exclude=/known_hosts", source, f"{sync_host}:extensa-runs/{pod_id}/"],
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
                    sync(directory, pod_id, ssh)
            status = proc.wait()
            if phase == "train":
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
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            try:
                runner(api, pod_id, job, start, directory)
            except BaseException:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if (directory / "run.log").exists() and time.monotonic() < start + job["hard"] - 6:
                    sync(directory, pod_id, logs_only=True)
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
    parser.add_argument("--tier", choices=TIERS, default="tier2")
    parser.add_argument("--network-volume-id")
    parser.add_argument("--image")
    parser.add_argument("--evaluator", default="/workspace/input/evaluate")
    parser.add_argument("--hf-secret", action="store_true", help="inject RunPod secret reference hf")
    parser.add_argument("--minutes", type=int, default=95)
    parser.add_argument("--max-hourly", type=float)
    parser.add_argument("--allow-gdp", choices=("on", "off", "auto"), default="auto")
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
