"""Local RunPod controller. Default is offline. Live mode needs a prebuilt image
with this checkout on PYTHONPATH, rsync, SSH, the account public key and a driver.

Driver API in addition to gdp_parity_gate: prepare(path) fills an absent cache
and writes .complete last. encoding_pairs() yields (served_ids, training_ids).
attach(model, plan) returns (PEFT model, optimizer). loss(model) returns one
scalar training loss. train(model, optimizer, plan, output_path, sync) must call
sync() after regenerating data and closing each checkpoint, and handle SIGTERM
by saving and returning. The controller relays only output_path to Electra.
"""

import argparse
import json
import math
import shlex
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from .runpod_h200_runner import gql, load_runpod_api_key
else:
    from runpod_h200_runner import gql, load_runpod_api_key

TIERS = {
    "tier1b": ("NVIDIA H200", 1, 96),
    "tier2": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, 128),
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


def plan(
    tier="tier2",
    image="extensa-training:local",
    network_volume_id=None,
    minutes=95,
    max_hourly=None,
    driver="extensa_training",
    allow_gdp="auto",
):
    gpu, count, cpus = TIERS[tier]
    if max_hourly is None:
        max_hourly = {"tier1b": 7, "tier2": 12, "tier3": 40}[tier]
    hard = minutes * 60
    soft = hard - 900
    if soft <= 180 or not math.isfinite(max_hourly) or not 0 < max_hourly <= 90:
        raise ValueError("need >18 minutes and positive hourly ceiling <= $90")
    # Reserve ten seconds of the smoke allowance for log recovery and termination.
    smoke = min(180, math.floor(1800 / max_hourly)) - 10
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
    if network_volume_id:
        spec["networkVolumeId"] = network_volume_id
    else:
        spec["volumeInGb"] = 220
    return {
        "payload": {"query": DEPLOY, "variables": {"input": spec}},
        "preflight": ACCOUNT,
        "max_hourly": max_hourly,
        "smoke": smoke,
        "soft": soft,
        "hard": hard,
        "command": render_script(cpus, count, driver, allow_gdp),
    }


def render_script(cpus, count, driver, allow_gdp):
    return f"""set -euo pipefail
test "$RUNPOD_CPU_COUNT" -ge {cpus}
test "$(nproc)" -ge {cpus}
test "$RUNPOD_GPU_COUNT" -eq {count}
export UNSLOTH_ALLOW_CUDNN_SDPA_D256=0
export HF_HOME=/workspace/hf
mkdir -p "/workspace/results/$RUNPOD_POD_ID"
exec timeout --signal=TERM --kill-after=890s "$SOFT_SECONDS" python -u - <<'PYTHON'
import importlib, os
from pathlib import Path
import torch
from tools.lora_train.gdp_parity_gate import gate

torch.backends.cuda.enable_cudnn_sdp(False)
driver = importlib.import_module({driver!r})
path = Path("/workspace/model")
out = Path("/workspace/results") / os.environ["RUNPOD_POD_ID"]
if not (path / ".complete").is_file():
    driver.prepare(path)
if not (path / ".complete").is_file():
    raise RuntimeError("incomplete model cache")
model, read = driver.load(path)
seen = 0
for served, training in driver.encoding_pairs():
    if not len(served) or list(served) != list(training):
        raise ValueError("G-ENC mismatch")
    seen += 1
if not seen:
    raise ValueError("empty G-ENC")
plan = gate(model, read, getattr(driver, "forward_pair", None), {allow_gdp!r})
print("G-GDP", len(plan.config["target_modules"]), plan.reason)
model, optimizer = driver.attach(model, plan)
hooks = plan.install(model, optimizer)
torch.backends.cuda.enable_cudnn_sdp(False)
optimizer.zero_grad(set_to_none=True)
loss = driver.loss(model)
if not torch.isfinite(loss).all():
    raise ValueError("G-NAN loss")
loss.backward()
params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
if not params:
    raise ValueError("G-NAN missing gradients")
torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
optimizer.step()
optimizer.zero_grad(set_to_none=True)
print("EXTENSA_SMOKE_OK", flush=True)
driver.train(model, optimizer, plan, out, lambda: print("EXTENSA_SYNC", flush=True))
PYTHON
"""


def active(account):
    return {p["id"] for p in account["activePods"] if p["desiredStatus"] != "TERMINATED"}


def terminate(api, pod_id):
    for attempt in range(3):
        try:
            api(TERMINATE, {"input": {"podId": pod_id}})
        except (OSError, RuntimeError, ValueError, LookupError, TypeError):
            pass
        try:
            if pod_id not in active(api(ACCOUNT, {})["myself"]):
                return
        except (OSError, RuntimeError, ValueError, LookupError, TypeError):
            pass
        if attempt != 2:
            time.sleep(1)
    raise RuntimeError(f"unverified termination of {pod_id}")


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
    subprocess.run(
        ["rsync", "-rt", "--mkpath", source, f"electra:extensa-runs/{pod_id}/"],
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
        "-p",
        str(port["publicPort"]),
        "root@" + port["ip"],
    ]
    remaining = int(start + job["soft"] - time.monotonic())
    command = [*ssh, f"SOFT_SECONDS={remaining} bash -s"]
    with (directory / "run.log").open("w", buffering=1) as log:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        ready = False
        try:
            proc.stdin.write(job["command"])
            proc.stdin.close()
            for line in proc.stdout:
                log.write(line)
                if line.strip() == "EXTENSA_SMOKE_OK" and not ready:
                    ready = True
                    signal.setitimer(signal.ITIMER_REAL, max(0.001, start + job["hard"] - time.monotonic()))
                elif line.strip() == "EXTENSA_SYNC" and ready:
                    sync(directory, pod_id, ssh)
            status = proc.wait()
            if ready:
                sync(directory, pod_id, ssh)
            if not ready or status not in (0, 124):
                raise RuntimeError(f"pod command failed ({status})")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def launch(job, api, runner=run_remote):
    account = api(ACCOUNT, {})["myself"]
    balance = float(account["clientBalance"])
    if active(account) or not math.isfinite(balance) or balance < job["max_hourly"] * job["hard"] / 3600 + 2:
        raise RuntimeError("active pods or insufficient balance")
    payload = job["payload"]

    def abort(*_):
        raise TimeoutError("interrupted or guard deadline reached")

    start = time.monotonic()
    previous_term = signal.signal(signal.SIGTERM, abort)
    try:
        pod = api(payload["query"], payload["variables"])["podFindAndDeployOnDemand"]
        pod_id = pod["id"]
        if not pod_id:
            raise RuntimeError("empty deployment id")
    except BaseException:
        # Never retry a create mutation. Reconcile only the unique name we submitted.
        name = payload["variables"]["input"]["name"]
        for attempt in range(3):
            try:
                pods = api(ACCOUNT, {})["myself"]["activePods"]
            except (OSError, RuntimeError, ValueError, LookupError, TypeError):
                pods = []
            matches = [p for p in pods if p["name"] == name]
            if len(matches) == 1:
                terminate(api, matches[0]["id"])
                break
            if attempt < 2:
                time.sleep(1)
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
        remaining = start + job["smoke"] - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("deployment exhausted smoke budget")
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
            terminate(api, pod_id)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=TIERS, default="tier2")
    parser.add_argument("--network-volume-id")
    parser.add_argument("--image")
    parser.add_argument("--driver", default="extensa_training")
    parser.add_argument("--minutes", type=int, default=95)
    parser.add_argument("--max-hourly", type=float)
    parser.add_argument("--allow-gdp", choices=("on", "off", "auto"), default="auto")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and not args.image:
        parser.error("--execute requires a prebuilt --image")
    job = plan(
        args.tier,
        args.image or "extensa-training:local",
        args.network_volume_id,
        args.minutes,
        args.max_hourly,
        args.driver,
        args.allow_gdp,
    )
    if not args.execute:
        print(json.dumps(job, indent=2))
        return
    key = load_runpod_api_key()

    def api(query, variables):
        try:
            return gql(key, query, variables, timeout_s=6)
        except (OSError, RuntimeError, ValueError, LookupError, TypeError):
            raise RuntimeError("RunPod request failed") from None

    launch(job, api)


if __name__ == "__main__":
    main()
