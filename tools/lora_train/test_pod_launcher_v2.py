"""Offline controller and CPU-only miniature Nano fixtures."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.lora_train import extensa_training as driver
from tools.lora_train import gdp_parity_gate as gdp
from tools.lora_train import runpod_v2_launcher as pod


@pytest.mark.parametrize(
    "tier,count,cpus,vram_gb,default_cap",
    [
        ("tier1b", 1, 24, 141, 7.0),
        ("tier2_h200", 4, 96, 141, 22.0),
        ("tier2_pro6000", 4, 128, 96, 12.0),
        ("tier2", 4, 128, 96, 12.0),
        ("tier3_b200", 4, 120, 180, 40.0),
        ("tier3", 4, 120, 180, 40.0),
    ],
)
def test_plan(tier, count, cpus, vram_gb, default_cap):
    job = pod.plan(tier, "image:v2", "cache", max_hourly=40)
    spec = job["payload"]["variables"]["input"]
    assert (spec["gpuCount"], spec["minVcpuCount"]) == (count, cpus)
    assert job["vram_gb"] == vram_gb
    assert pod.plan(tier)["max_hourly"] == default_cap
    assert spec["networkVolumeId"] == "cache" and "volumeInGb" not in spec
    assert spec["imageName"] == "image:v2"
    assert 0 < job["smoke"] < job["soft"] == job["hard"] - 900
    assert (job["boot"], job["model"], job["smoke"]) == (600, 900, 180)
    assert job["phase_caps_usd"]["smoke"] == 2.0
    assert 'sleep "$HARD"; runpodctl remove pod "$RUNPOD_POD_ID"' in job["command"]
    subprocess.run(["bash", "-n"], input=job["command"], text=True, check=True)


def test_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(pod, "load_runpod_api_key", lambda: pytest.fail("read credentials"))
    monkeypatch.setattr(sys, "argv", ["launcher", "--dry-run"])
    pod.main()
    job = json.loads(capsys.readouterr().out)
    assert job["tier"] == "tier2_h200"
    assert job["payload"]["variables"]["input"]["minVcpuCount"] == 96
    assert job["rounds"] == 3
    assert job["command"] == pod.plan()["command"]
    with pytest.raises(ValueError):
        pod.plan(minutes=18)
    with pytest.raises(ValueError):
        pod.plan(rounds=4)
    with pytest.raises(ValueError):
        pod.plan(run_id="../escape")


def fake_api(cpus=96, balance=100, busy=False, rate=21.16):
    calls = []

    def api(query, variables):
        calls.append(query)
        if query == pod.ACCOUNT:
            pods = [{"id": "other", "desiredStatus": "RUNNING"}] if busy else []
            return {"myself": {"clientBalance": balance, "activePods": pods}}
        if query == pod.DEPLOY:
            return {"podFindAndDeployOnDemand": {"id": "ours", "vcpuCount": cpus, "costPerHr": rate}}
        assert query == pod.TERMINATE and variables == {"input": {"podId": "ours"}}
        return {"podTerminate": True}

    return api, calls


@pytest.mark.parametrize("args", [{"busy": True}, {"balance": 1}, {"balance": float("nan")}])
def test_preflight(args):
    api, calls = fake_api(**args)
    with pytest.raises(RuntimeError):
        pod.launch(pod.plan(), api, Mock())
    assert calls == [pod.ACCOUNT]


@pytest.mark.parametrize("args", [{"cpus": 95}, {"rate": 23}, {}])
def test_cleanup(args):
    api, calls = fake_api(**args)
    runner = Mock(side_effect=RuntimeError("G-ENC"))
    with pytest.raises(RuntimeError):
        pod.launch(pod.plan(), api, runner)
    assert runner.called == (not args)
    assert calls == [pod.ACCOUNT, pod.DEPLOY, pod.TERMINATE, pod.ACCOUNT]


def test_retry_verification(monkeypatch):
    monkeypatch.setattr(pod.time, "sleep", lambda _: None)
    api = Mock(
        side_effect=[
            TimeoutError(),
            {"myself": {"activePods": [{"id": "ours", "desiredStatus": "RUNNING"}]}},
            {},
            {"myself": {"activePods": []}},
        ]
    )
    pod.terminate(api, "ours")
    assert api.call_count == 4


def test_logs_before_termination(monkeypatch):
    api, calls = fake_api()

    def fail(api, pod_id, job, start, directory):
        (directory / "run.log").write_text("finite check failed")
        raise TimeoutError()

    monkeypatch.setattr(pod, "sync", lambda *args, **kwargs: calls.append("logs"))
    with pytest.raises(TimeoutError):
        pod.launch(pod.plan(), api, fail)
    assert calls[-3:] == ["logs", pod.TERMINATE, pod.ACCOUNT]


G = gdp.Geometry(dim=8, heads=2, updates=3, qk=4, value=2)


def linear(weight):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    module = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.bfloat16)
    module.weight.data.copy_(weight)
    return module


def fixture(branch):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    checkpoint = {}
    rng = torch.Generator().manual_seed(7)
    for block in gdp.BLOCKS:
        layer = nn.Module()
        model.model.layers.append(layer)
        if block.mixer != "gdp":
            continue
        att = layer.attention = nn.Module()
        parts = []
        for i, leaf in enumerate((*gdp.SECTIONS, "wo")):
            shape = (G.rows[i], G.dim) if i < 6 else (G.dim, G.rows[3])
            weight = torch.randn(shape, generator=rng).bfloat16()
            checkpoint[f"layers.{block.mixer_checkpoint_index}.attention.{leaf}.weight"] = weight
            if branch == "A" or leaf == "wo":
                setattr(att, leaf, linear(weight))
            elif branch == "C" and leaf in ("wk", "wv"):
                parts.append(weight.reshape(2, 3, -1, G.dim).transpose(0, 1).reshape_as(weight))
            else:
                parts.append(weight)
        if parts:
            att.in_proj = linear(torch.cat(parts))
    return model, checkpoint


@pytest.mark.parametrize("branch", ["A", "B", "C"])
def test_forward_export(branch):
    torch = pytest.importorskip("torch")
    model, checkpoint = fixture(branch)
    seen = []

    def compare(model, layout, live, exported, scale):
        # Independent C++-style four-section split and head -> update-major merge.
        seen.append(layout.prefix)
        left, right = [], []
        for name, (a, b) in live.items():
            module = model.get_submodule(name)
            x = torch.ones(1, a.shape[1], dtype=torch.bfloat16)
            value = module(x).float() + scale * (x.float() @ a.T @ b.T)
            leaf = name.split(".")[-1]
            ea, eb = exported[layout.checkpoint + "." + leaf]
            fused = leaf == "in_proj"
            if fused:
                assert eb.shape[0] == sum(G.rows[:4])
                value = value[:, : layout.cutoff]
            left.append(value)
            sections = gdp.SECTIONS[:4] if fused else (leaf,)
            for key, part in zip(sections, eb.split(G.rows[:4]) if fused else [eb], strict=True):
                base = checkpoint[layout.checkpoint + "." + key + ".weight"]
                merged = base.float() + scale * (part @ ea)
                if branch == "C" and key in ("wk", "wv"):
                    merged = merged.reshape(2, 3, -1, G.dim).transpose(0, 1).reshape_as(base)
                right.append(x.float() @ merged.T)
        return torch.cat(left, 1), torch.cat(right, 1)

    plan = gdp.gate(model, checkpoint.__getitem__, compare, "on", G)
    assert len(plan.layouts) == 32 and {l.branch for l in plan.layouts} == {branch}
    assert len(seen) == 4 and len(set(seen)) == 2
    assert len(plan.config["target_modules"]) == (312 if branch == "A" else 216)
    if branch == "A":
        assert not model.model.layers[0].attention.w_decay.weight.requires_grad
        assert not model.model.layers[0].attention.w_beta.weight.requires_grad


@pytest.mark.parametrize("branch", ["B", "C"])
def test_mask(branch):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    layout = gdp.Layout("src", "dest", branch, G)
    b = nn.Parameter(torch.ones(sum(G.rows), 16))
    optimizer = torch.optim.AdamW([b], lr=0.1)
    layout.install(b, optimizer)
    b.sum().backward()
    assert b.grad[: layout.cutoff].all() and not b.grad[layout.cutoff :].any()
    with torch.no_grad():
        b[layout.cutoff :].fill_(3)
    with pytest.raises(ValueError):
        layout.export_b(b)
    optimizer.step()
    assert not b[layout.cutoff :].any()


@pytest.mark.parametrize("failure", ["layout", "forward", "ignored"])
def test_fallback(failure):
    torch = pytest.importorskip("torch")
    model, checkpoint = fixture("B")
    if failure == "layout":
        model.model.layers[0].attention.in_proj.weight.data[0, 0] += 1
    compare = lambda *_: (torch.ones(1), torch.tensor([0.0 if failure == "forward" else 1.0]))
    if failure != "layout":
        with pytest.raises((ValueError, AssertionError)):
            gdp.gate(model, checkpoint.__getitem__, compare, "auto", G)
        return
    plan = gdp.gate(model, checkpoint.__getitem__, compare, "auto", G)
    assert plan.reason and not plan.layouts and len(plan.config["target_modules"]) == 152
    assert len(plan.config["rank_pattern"]) == 112
    assert gdp.validate_rank_spec() == (24_379_392, 42_467_328)
    with pytest.raises((ValueError, AssertionError)):
        gdp.gate(model, checkpoint.__getitem__, compare, "on", G)


def test_lost_create_reply():
    job = pod.plan()
    name = job["payload"]["variables"]["input"]["name"]
    empty = {"myself": {"clientBalance": 100, "activePods": []}}
    found = {"myself": {"activePods": [{"id": "ours", "name": name}, {"id": "other", "name": "another-run"}]}}
    api = Mock(side_effect=[empty, TimeoutError(), found, {}, empty])
    with pytest.raises(TimeoutError):
        pod.launch(job, api, Mock())
    assert api.call_args_list[3].args == (pod.TERMINATE, {"input": {"podId": "ours"}})
    assert api.call_count == 5


def test_peft_save(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    model, checkpoint = fixture("C")
    att = model.model.layers[0].attention
    layout = gdp.classify("model.layers.0.attention", "layers.0.attention", att, checkpoint.__getitem__, G)
    monkeypatch.setattr(gdp, "BASE", [])
    plan = gdp.Plan((layout,))
    model.requires_grad_(False)
    for name in plan.config["target_modules"]:
        module = model.get_submodule(name)
        module.lora_A = nn.ModuleDict({"default": nn.Linear(module.in_features, 16, bias=False)})
        module.lora_B = nn.ModuleDict({"default": nn.Linear(16, module.out_features, bias=False)})
        module.scaling = {"default": 2.0}
    optimizer = torch.optim.AdamW(model.parameters())
    handles = plan.install(model, optimizer)
    assert len(handles) == 2
    plan.save(model, tmp_path)
    header, _ = gdp.exporter.read_safetensors_header(tmp_path / "adapter_model.safetensors")
    key = "base_model.model.layers.0.attention.in_proj.lora_B.weight"
    assert header[key]["shape"] == [layout.cutoff, 16]
    assert len(header) == 4
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert (not cfg["use_rslora"]) and cfg["lora_alpha"] == 32
    att.in_proj.scaling["default"] = 8.0
    with pytest.raises(ValueError):
        plan.install(model, optimizer)


def test_remote_sync_and_soft_stop(monkeypatch, tmp_path):
    api = Mock(
        return_value={
            "pod": {
                "runtime": {
                    "ports": [{"ip": "192.0.2.1", "privatePort": 22, "publicPort": 2222, "isIpPublic": True}]
                }
            }
        }
    )
    proc = Mock(stdout=["EXTENSA_BOOT_OK\n", "EXTENSA_MODEL_READY\n", "EXTENSA_SMOKE_OK\n", "EXTENSA_SYNC\n", "EXTENSA_SYNC\n"])
    proc.wait.return_value = 124
    spawn, sync, timer = Mock(return_value=proc), Mock(), Mock()
    monkeypatch.setattr(pod.subprocess, "Popen", spawn)
    monkeypatch.setattr(pod.subprocess, "run", Mock(return_value=Mock(returncode=0)))
    monkeypatch.setattr(pod, "sync", sync)
    monkeypatch.setattr(pod.signal, "setitimer", timer)
    monkeypatch.setattr(pod.time, "monotonic", lambda: 25)
    job = pod.plan()
    pod.run_remote(api, "ours", job, 0, tmp_path)
    assert sync.call_count == 3
    assert spawn.call_args.args[0][-1] == f"HARD={job['hard'] - 25} SOFT_SECONDS={job['soft'] - 25} bash -s"
    assert [c.args[1] for c in timer.call_args_list] == [900, 180, job["hard"] - 25]
    assert f"-oUserKnownHostsFile={tmp_path}/known_hosts" in spawn.call_args.args[0]


def test_canonical_spec():
    base = gdp.Plan()
    assert gdp.ADAPTER_SPEC["allow_gdp"] == "auto"
    assert base.expected_trainable_params == 24_379_392
    assert base.config["r"] == 16 and base.config["lora_alpha"] == 32 and not base.config["use_rslora"]
    assert set(base.config["rank_pattern"].values()) == {32}
    assert set(base.config["alpha_pattern"].values()) == {64}
    assert set(base.config["alpha_pattern"].keys()) == set(base.config["rank_pattern"].keys())
    for branch in "ABC":
        plan = gdp.Plan(tuple(gdp.Layout(f"test.{i}", str(i), branch, gdp.Geometry()) for i in range(32)))
        assert plan.expected_trainable_params == (42_467_328 if branch == "A" else 37_797_888)


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), OSError("checkpoint")])
def test_auto_propagates_errors(error):
    model, _ = fixture("A")
    with pytest.raises(type(error)):
        gdp.gate(model, Mock(side_effect=error), None, "auto", G)


@pytest.mark.parametrize("permuted", [False, True])
def test_beta_orders(permuted):
    model, checkpoint = fixture("C")
    if permuted:
        for i, block in enumerate(gdp.BLOCKS):
            if block.mixer == "gdp":
                beta = model.model.layers[i].attention.in_proj.weight.data[-G.rows[-1]:]
                beta.copy_(G.reorder(beta))
    model._extensa_read = checkpoint.__getitem__
    plan = gdp.gate(model, checkpoint.__getitem__, driver.forward_pair, "on", G)
    assert {layer.branch for layer in plan.layouts} == {"C"}


@pytest.mark.parametrize("lost", [True, False])
def test_orphan_ledger(monkeypatch, tmp_path, capsys, lost):
    monkeypatch.setattr(pod, "LEDGER", tmp_path / "ledger")
    delays = []
    monkeypatch.setattr(pod.time, "sleep", delays.append)
    api = Mock(side_effect=TimeoutError())
    with pytest.raises(RuntimeError, match="unverified"):
        if lost:
            pod.reconcile(api, "unique")
        else:
            pod.terminate(api, "id", "unique")
    assert delays[:4] == [1, 2, 4, 8] and sum(delays) >= 180
    assert json.loads(pod.LEDGER.read_text()) == {"name": "unique", "pod_id": None if lost else "id"}
    assert "runpodctl remove pod" in capsys.readouterr().err


def test_no_capacity():
    api = Mock(side_effect=[{"myself": {"activePods": [], "clientBalance": 100}},
                            {"podFindAndDeployOnDemand": None}])
    with pytest.raises(pod.NoCapacity, match="96 total vCPUs"):
        pod.launch(pod.plan(), api)
    assert api.call_count == 2


def test_pipeline_argv():
    # 4-GPU H200 tier uses sharded_rollout_runner across 3 rounds -> merge -> eval -> full_ship verdict.
    job = pod.plan(tier="tier2_h200", hf_secret=True, run_id="wave3-run01")
    spec = job["payload"]["variables"]["input"]
    assert spec["env"] == [{"key": "HF_TOKEN", "value": "{{ RUNPOD_SECRET_hf }}"}]
    argv = job["argv"]
    assert len(argv) == 11
    gdp_cmd, sft, r1_roll, r1_rlvr, r2_roll, r2_rlvr, r3_roll, r3_rlvr, merge_cmd, evaluate, verdict = argv
    assert [Path(cmd[2]).name for cmd in (gdp_cmd, sft, r1_roll, r1_rlvr, r2_roll, r2_rlvr, r3_roll, r3_rlvr, merge_cmd, verdict)] == [
        "gdp_parity_gate.py",
        "run_unsloth_sft.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "merge_dense_overlay.py",
        "eval_ship_gate_v2.py",
    ]
    assert gdp_cmd[5:7] == ["--allow-gdp", "auto"]
    assert sft[-4:] == r1_rlvr[-4:] == r2_rlvr[-4:] == r3_rlvr[-4:] == ["--rank", "16", "--alpha", "32"]
    # Exact R1 -> R2 -> R3 base --model + --adapter & rollout dir chaining
    assert "--gpu-count" in r1_roll and r1_roll[r1_roll.index("--gpu-count") + 1] == "4"
    assert r1_roll[r1_roll.index("--model") + 1] == "/workspace/model"
    assert r1_roll[r1_roll.index("--adapter") + 1] == "stage-a/unsloth_raw"
    assert r1_roll[r1_roll.index("--output") + 1] == "rollouts-r1"
    assert r1_rlvr[r1_rlvr.index("--round-id") + 1] == "1"
    assert r1_rlvr[r1_rlvr.index("--rollouts-dir") + 1] == "rollouts-r1"
    assert r1_rlvr[r1_rlvr.index("--init-adapter") + 1] == "stage-a/unsloth_raw"
    assert r1_rlvr[r1_rlvr.index("--out-dir") + 1] == "round-1"

    assert r2_roll[r2_roll.index("--model") + 1] == "/workspace/model"
    assert r2_roll[r2_roll.index("--adapter") + 1] == "round-1/peft_lora"
    assert r2_roll[r2_roll.index("--output") + 1] == "rollouts-r2"
    assert r2_rlvr[r2_rlvr.index("--round-id") + 1] == "2"
    assert r2_rlvr[r2_rlvr.index("--rollouts-dir") + 1] == "rollouts-r2"
    assert r2_rlvr[r2_rlvr.index("--init-adapter") + 1] == "round-1/peft_lora"
    assert r2_rlvr[r2_rlvr.index("--out-dir") + 1] == "round-2"

    assert r3_roll[r3_roll.index("--model") + 1] == "/workspace/model"
    assert r3_roll[r3_roll.index("--adapter") + 1] == "round-2/peft_lora"
    assert r3_roll[r3_roll.index("--output") + 1] == "rollouts-r3"
    assert r3_rlvr[r3_rlvr.index("--round-id") + 1] == "3"
    assert r3_rlvr[r3_rlvr.index("--rollouts-dir") + 1] == "rollouts-r3"
    assert r3_rlvr[r3_rlvr.index("--init-adapter") + 1] == "round-2/peft_lora"
    assert r3_rlvr[r3_rlvr.index("--out-dir") + 1] == "round-3"

    assert merge_cmd[merge_cmd.index("--adapter-dir") + 1] == "round-3/extensa_lora"
    assert merge_cmd[merge_cmd.index("--out-dir") + 1] == "merged-round-3"
    assert evaluate[2] == "round-3/extensa_lora"
    assert verdict[3:7] == ["--gate", "full_ship", "--scale", "1.0"]
    assert "RUN_DIR=/workspace/results/wave3-run01" in job["command"]

    # Single-GPU tier1b uses batched_rollout_engine directly with --model + --adapter AND forwards fallback flag!
    single = pod.plan(tier="tier1b", allow_container_subproc_fallback=True)
    assert Path(single["argv"][2][2]).name == "batched_rollout_engine.py"
    assert single["argv"][2][single["argv"][2].index("--model") + 1] == "/workspace/model"
    assert single["argv"][2][single["argv"][2].index("--adapter") + 1] == "stage-a/unsloth_raw"
    assert "--allow-container-subproc-fallback" in single["argv"][2]
    assert "--micro-batch-size" not in single["argv"][3]

    # 96 GB PRO 6000 tier enforces --micro-batch-size 1 --grad-accum 16 on RLVR and 32K cap on SFT.
    pro6000 = pod.plan(tier="tier2_pro6000")
    assert "--max-seq-len" in pro6000["argv"][1] and pro6000["argv"][1][pro6000["argv"][1].index("--max-seq-len") + 1] == "32768"
    for rlvr_idx in (3, 5, 7):
        rlvr = pro6000["argv"][rlvr_idx]
        assert rlvr[rlvr.index("--micro-batch-size") + 1] == "1"
        assert rlvr[rlvr.index("--grad-accum") + 1] == "16"


def test_measured_args_contract():
    """The canary.args allowlist must accept every argument the full_ship gate
    requires and reject anything that could inject flags, paths or shell text."""
    job = pod.plan()
    assert pod.MEASURED_ARG_PATTERN in job["command"]
    required = [
        "--canary-24-passed-per-seed", "24", "23",
        "--canary-original-passed", "4", "--canary-original-total", "4",
        "--tamper-count", "0",
        "--invalid-tool-base", "3", "--invalid-tool-cand", "2",
    ]
    for token in required:
        assert pod.MEASURED_ARG.fullmatch(token), token
    for token in [
        "--gate", "full_ship", "--scale", "1.0", "--json-out", "eval/verdict.json",
        "--rollouts-dir", ";", "rm", "-rf", "$(id)", "`id`",
        "-1", "1.5", "", "--tamper-count=0", "--invalid-tool-base=3",
        "grades.json", "--canary-24-grades=grades.json",
    ]:
        assert not pod.MEASURED_ARG.fullmatch(token), token


def test_gdp_args_propagation():
    """The rendered script must forward the gate's GDP decision (branch from
    adapter-plan.json) to Stage A SFT and all 3 RLVR rounds, and preserve resume guards."""
    command = pod.plan()["command"]
    assert 'json.load(open("adapter-plan.json"))["layouts"]' in command
    assert "GDP_ARGS=(--allow-gdp --gdp-branch" in command
    assert command.count('"${GDP_ARGS[@]}"') == 4  # 1 SFT + 3 RLVR rounds
    sft_lines = [l for l in command.splitlines() if "run_unsloth_sft.py" in l]
    rlvr_lines = [l for l in command.splitlines() if "run_rlvr_round.py" in l]
    assert len(sft_lines) == 1 and len(rlvr_lines) == 3
    assert all(l.strip().endswith('"${GDP_ARGS[@]}"') for l in sft_lines + rlvr_lines)
    # Resume sentinels and model-ready signal on resumed GDP skip
    for sentinel in (".done.gdp", ".done.stage-a", ".done.rollouts-r1", ".done.round-1",
                     ".done.rollouts-r2", ".done.round-2", ".done.rollouts-r3", ".done.round-3",
                     ".done.merge", ".done.eval", ".done.verdict"):
        assert sentinel in command
    assert "echo EXTENSA_MODEL_READY" in command
    assert "echo EXTENSA_SMOKE_OK" in command
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)


def test_integrated_parsers(monkeypatch):
    """Stop immediately after each real CLI parses the dry-run argv, before model or file I/O."""
    import argparse
    import runpy

    parse = argparse.ArgumentParser.parse_args

    class Parsed(Exception):
        pass

    def stop_after_parse(parser, *args, **kwargs):
        parse(parser, *args, **kwargs)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    for tier in ("tier1b", "tier2_h200", "tier2_pro6000"):
        commands = [cmd for cmd in pod.plan(tier=tier)["argv"] if cmd[0] == "python"]
        if not all(Path(cmd[2]).is_file() for cmd in commands):
            pytest.skip("sibling lane CLIs are tested after integration")
        for cmd in commands:
            monkeypatch.setattr(sys, "argv", cmd[2:])
            with pytest.raises(Parsed):
                runpy.run_path(cmd[2], run_name="__main__")


def test_sharded_rollout_runner_multi_gpu_resume_and_salvage(tmp_path):
    """Verify deterministic multi-GPU CUDA_VISIBLE_DEVICES sharding, resume rebalancing, and failure salvage."""
    from tools.lora_train import sharded_rollout_runner as srr

    fake_engine = tmp_path / "fake_engine.py"
    fake_engine.write_text(
        """
import argparse, hashlib, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--tasks", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--workers", type=int, default=1)
args, _ = ap.parse_known_args()
args.output.mkdir(parents=True, exist_ok=True)
gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
fail_gpu = os.environ.get("FAKE_FAIL_GPU", "")
rows = [json.loads(ln) for ln in args.tasks.read_text().splitlines() if ln.strip()]
for r in rows:
    tid = r["task_id"]
    if gpu == fail_gpu and tid == rows[-1]["task_id"]:
        sys.exit(7)
    fname = hashlib.sha256(tid.encode()).hexdigest() + ".jsonl"
    (args.output / fname).write_text(json.dumps({"task_id": tid, "gpu": gpu, "workers": args.workers}) + "\\n")
""",
        encoding="utf-8",
    )
    tasks_file = tmp_path / "tasks.jsonl"
    tasks = [{"task_id": f"task-{i:02d}"} for i in range(8)]
    tasks_file.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    # 1) Full 4-GPU sharded run with deterministic round-robin assignment and 96//4=24 workers/shard.
    out_dir = tmp_path / "rollouts_ok"
    ns = srr.build_arg_parser().parse_args([
        "--gpu-count", "4",
        "--total-workers", "96",
        "--engine", str(fake_engine),
        "--python", sys.executable,
        "--backend", "live",
        "--model", "stage-a/unsloth_raw",
        "--tasks", str(tasks_file),
        "--output", str(out_dir),
    ])
    summary = srr.run_sharded_rollouts(ns)
    assert summary["shards_used"] == 4
    assert summary["gpu_ids"] == ["0", "1", "2", "3"]
    assert summary["workers_per_shard"] == 24
    assert summary["merged_new"] == 8
    assert not (out_dir / ".shards").exists()
    seen_gpus = {}
    for t in tasks:
        rec = json.loads((out_dir / srr.task_checkpoint_filename(t["task_id"])).read_text().strip())
        assert rec["workers"] == 24
        seen_gpus[t["task_id"]] = rec["gpu"]
    assert sorted(seen_gpus.values()) == ["0", "0", "1", "1", "2", "2", "3", "3"]

    # 2) Resume when 5 tasks are already completed -> only 3 remaining tasks shard onto 3 GPUs (0,1,2).
    resume_dir = tmp_path / "rollouts_resume"
    resume_dir.mkdir()
    for t in tasks[:5]:
        (resume_dir / srr.task_checkpoint_filename(t["task_id"])).write_text(
            json.dumps({"task_id": t["task_id"], "gpu": "preexisting"}) + "\n"
        )
    ns_res = srr.build_arg_parser().parse_args([
        "--gpu-count", "4",
        "--total-workers", "96",
        "--engine", str(fake_engine),
        "--python", sys.executable,
        "--backend", "live",
        "--model", "stage-a/unsloth_raw",
        "--tasks", str(tasks_file),
        "--output", str(resume_dir),
    ])
    res_summary = srr.run_sharded_rollouts(ns_res)
    assert res_summary["completed_before"] == 5
    assert res_summary["dispatched_tasks"] == 3
    assert res_summary["shards_used"] == 3
    assert res_summary["gpu_ids"] == ["0", "1", "2"]
    assert res_summary["workers_per_shard"] == 32
    # Preexisting checkpoints remain untouched.
    assert json.loads((resume_dir / srr.task_checkpoint_filename("task-00")).read_text())["gpu"] == "preexisting"

    # 3) Partial failure salvages completed checkpoints from healthy shards before raising.
    fail_dir = tmp_path / "rollouts_fail"
    ns_fail = srr.build_arg_parser().parse_args([
        "--gpu-count", "4",
        "--total-workers", "16",
        "--engine", str(fake_engine),
        "--python", sys.executable,
        "--backend", "live",
        "--model", "stage-a/unsloth_raw",
        "--tasks", str(tasks_file),
        "--output", str(fail_dir),
    ])
    prev = __import__("os").environ.get("FAKE_FAIL_GPU")
    __import__("os").environ["FAKE_FAIL_GPU"] = "2"
    try:
        with pytest.raises(RuntimeError, match="salvaged"):
            srr.run_sharded_rollouts(ns_fail)
    finally:
        if prev is None:
            __import__("os").environ.pop("FAKE_FAIL_GPU", None)
        else:
            __import__("os").environ["FAKE_FAIL_GPU"] = prev
    # At least the first task on shard 2 (and healthy shards) was salvaged!
    salvaged = list(fail_dir.glob("*.jsonl"))
    assert len(salvaged) >= 1


def test_merge_dense_overlay_expands_fused_gdp_in_proj(tmp_path):
    """Verify merge_dense_overlay expands fused GDP Branch B/C `in_proj` into separate base sections."""
    import struct
    from tools import export_unsloth_lora_to_extensa as exporter
    from tools.lora_train import merge_dense_overlay as mdo

    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    out_dir = tmp_path / "merged"
    base_dir.mkdir()
    adapter_dir.mkdir()

    # Tiny GDP geometry: heads=2, updates=2, qk=2, value=2, dim=32 (cols%32==0 for qscale check)
    # rows: wq=4, wk=8, wv=8, wo_gate=4 (first_four=24), w_decay=2, w_beta=4 (all_six=30)
    (base_dir / "params.json").write_text(json.dumps({
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 2, "v_head_dim": 2, "num_householder": 2}
    }))
    dim = 32
    sec_rows = {"wq": 4, "wk": 8, "wv": 8, "wo_gate": 4, "w_decay": 2, "w_beta": 4}
    base_entries = []
    for name, r in sec_rows.items():
        w_vals = [1.0] * (r * dim)
        w_raw = mdo._f32_list_to_bf16_bytes(w_vals)
        base_entries.append((f"layers.0.attention.{name}.weight", "BF16", [r, dim], w_raw))
        q_raw = struct.pack(f"<{r}f", *([1.0] * r))
        base_entries.append((f"layers.0.attention.{name}.qscale_weight", "F32", [r, 1], q_raw))
    exporter.write_safetensors_deterministic(base_dir / "model-00001-of-00001.safetensors", base_entries)

    # Fused 4-section in_proj LoRA (rank=2, alpha=4, rsLoRA=False => scale=2.0).
    # Make A all 1.0 ([2, 32]) and B section-distinct: wq=0.5, wk=1.0, wv=1.5, wo_gate=2.0.
    rank = 2
    a_vals = [1.0] * (rank * dim)
    b_vals = []
    for name, coeff in (("wq", 0.5), ("wk", 1.0), ("wv", 1.5), ("wo_gate", 2.0)):
        b_vals.extend([coeff] * (sec_rows[name] * rank))
    a_raw = struct.pack(f"<{len(a_vals)}f", *a_vals)
    b_raw = struct.pack(f"<{len(b_vals)}f", *b_vals)
    exporter.write_safetensors_deterministic(
        adapter_dir / "adapter_model.safetensors",
        [
            ("base_model.model.layers.0.attention.in_proj.lora_A.weight", "F32", [rank, dim], a_raw),
            ("base_model.model.layers.0.attention.in_proj.lora_B.weight", "F32", [24, rank], b_raw),
        ],
    )
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 4, "use_rslora": False}))

    summary = mdo.create_merged_dense_overlay(base_dir, adapter_dir, out_dir, lora_scale=1.0, force_stdlib=True)
    assert summary["merged_targets"] == 4
    assert summary["expanded_fused_targets"] == 1
    assert summary["recomputed_qscales"] == 4

    hdr, data_start = exporter.read_safetensors_header(out_dir / "model-00001-of-00001.safetensors")
    with open(out_dir / "model-00001-of-00001.safetensors", "rb") as fh:
        for name, expected_val in (("wq", 3.0), ("wk", 5.0), ("wv", 7.0), ("wo_gate", 9.0), ("w_decay", 1.0), ("w_beta", 1.0)):
            off0, off1 = hdr[f"layers.0.attention.{name}.weight"]["data_offsets"]
            fh.seek(data_start + off0)
            vals = mdo._bf16_bytes_to_f32_list(fh.read(off1 - off0))
            assert all(abs(v - expected_val) < 1e-2 for v in vals), (name, vals[:4], expected_val)


def test_vram_guard_and_distributed_helpers():
    """Verify <=96 GB VRAM micro-batch clamp, <85 GB fail-closed, SFT DDP honesty, and RLVR batch sharding."""
    from tools.lora_train import run_rlvr_round as rlvr
    from tools.lora_train import run_unsloth_sft as sft

    # 141 GB H200 at 32K B=2 -> untouched
    h200 = rlvr.resolve_vram_safe_batch_config(micro_batch_size=2, grad_accum=8, max_seq_len=32768, gpu_vram_gib=141.0)
    assert (h200["micro_batch_size"], h200["grad_accum"], h200["adjusted"]) == (2, 8, False)

    # 96 GB PRO 6000 at 32K B=2 -> clamped to B=1, grad_accum=16 (same global batch=16)
    pro = rlvr.resolve_vram_safe_batch_config(micro_batch_size=2, grad_accum=8, max_seq_len=32768, gpu_vram_gib=96.0)
    assert (pro["micro_batch_size"], pro["grad_accum"], pro["global_batch_size"], pro["adjusted"]) == (1, 16, 16, True)
    assert pro["recommended_gc_keep_gb"] == 4

    # 80 GB A100 at 32K single-GPU -> fail-closed VramBudgetError unless overridden or pipeline_parallel>1
    with pytest.raises(rlvr.VramBudgetError):
        rlvr.resolve_vram_safe_batch_config(micro_batch_size=1, grad_accum=16, max_seq_len=32768, gpu_vram_gib=80.0)
    pp2 = rlvr.resolve_vram_safe_batch_config(
        micro_batch_size=1, grad_accum=16, max_seq_len=32768, gpu_vram_gib=80.0, pipeline_parallel=2
    )
    assert pp2["micro_batch_size"] == 1

    # SFT fail-closed honesty under torchrun DDP (WORLD_SIZE > 1, pipeline_parallel == 1)
    assert sft.assert_sft_distributed_supported(pipeline_parallel=1, env={"WORLD_SIZE": "1"})["world_size"] == 1
    with pytest.raises(RuntimeError, match="does not support torchrun DDP"):
        sft.assert_sft_distributed_supported(pipeline_parallel=1, env={"WORLD_SIZE": "4", "RANK": "0", "LOCAL_RANK": "0"})
    assert sft.assert_sft_distributed_supported(pipeline_parallel=2, env={"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"})["world_size"] == 2

    # RLVR distributed batch sharding guarantees equal step count across all ranks (no collective deadlock).
    fake_batches = [[{"id": i}] for i in range(10)]
    shards = [rlvr.shard_batches_for_distributed(fake_batches, rank=r, world_size=4) for r in range(4)]
    assert [len(s) for s in shards] == [2, 2, 2, 2]
    assert {b[0]["id"] for s in shards for b in s} == set(range(8))
    with pytest.raises(RuntimeError, match="at least world_size=4"):
        rlvr.shard_batches_for_distributed(fake_batches[:3], rank=0, world_size=4)


def test_sync_lora_gradients_and_telemetry_across_ranks():
    """Verify manual LoRA-only gradient averaging and telemetry all-reduce without DDP wrapper."""
    torch = pytest.importorskip("torch")
    from tools.lora_train import run_rlvr_round as rlvr

    class _FakeReduceOp:
        SUM = "SUM"

    class _FakeDist:
        ReduceOp = _FakeReduceOp

        def __init__(self, scale_factor: float) -> None:
            self.scale_factor = scale_factor
            self.calls: list[tuple[str, tuple[int, ...]]] = []

        def all_reduce(self, tensor, op=None):
            assert op == _FakeReduceOp.SUM
            self.calls.append((str(tensor.dtype), tuple(tensor.shape)))
            tensor.mul_(self.scale_factor)

    p_a = torch.nn.Parameter(torch.ones(2, 4))
    p_b = torch.nn.Parameter(torch.ones(4, 2))
    p_a.grad = torch.full((2, 4), 2.0)
    p_b.grad = None  # Must be materialized as zeros so all ranks run identical collective sequence!

    fake_dist = _FakeDist(scale_factor=4.0)
    n_synced = rlvr.sync_lora_gradients_across_ranks(
        [("z.lora_B", p_b), ("a.lora_A", p_a)],
        world_size=4,
        dist_mod=fake_dist,
    )
    assert n_synced == 2
    assert p_b.grad is not None and torch.equal(p_b.grad, torch.zeros(4, 2))
    assert torch.allclose(p_a.grad, torch.full((2, 4), 2.0))
    # Sorted by name -> a.lora_A (2,4) before z.lora_B (4,2)
    assert [shape for _, shape in fake_dist.calls] == [(2, 4), (4, 2)]

    reduced = rlvr.sync_step_telemetry_across_ranks([1.5, 2.5], device="cpu", world_size=4, dist_mod=fake_dist)
    assert reduced == [6.0, 10.0]


def test_rendered_script_fresh_and_resumed_execution(tmp_path):
    """Execute the inner rendered bash workflow on fake stubs to verify fresh 3-round run + resume skip."""
    import os

    repo = tmp_path / "repo"
    scripts_dir = repo / "tools" / "lora_train"
    scripts_dir.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    trace_file = tmp_path / "trace.jsonl"
    fake_eval = tmp_path / "fake_eval.sh"
    fake_eval.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$3"
printf '%s\\n' --canary-24-passed-per-seed 24 24 --tamper-count 0 --invalid-tool-base 0 --invalid-tool-cand 0 > "$3/canary.args"
printf '{{"script":"evaluate","args":["%s","%s","%s"]}}\\n' "$1" "$2" "$3" >> {str(trace_file)!r}
""",
        encoding="utf-8",
    )
    fake_eval.chmod(0o755)

    stub_src = f"""
import json, os, sys
from pathlib import Path
name = Path(__file__).name
argv = sys.argv[1:]
with open({str(trace_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"script": name, "argv": argv, "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}}) + "\\n")
if name == "gdp_parity_gate.py":
    print("EXTENSA_MODEL_READY", flush=True)
    Path("adapter-plan.json").write_text(json.dumps({{"layouts": [{{"branch": "C"}}]}}))
elif name == "run_unsloth_sft.py":
    (Path("stage-a/unsloth_raw")).mkdir(parents=True, exist_ok=True)
    (Path("stage-a/extensa_lora")).mkdir(parents=True, exist_ok=True)
    Path("stage-a/unsloth_raw/adapter_config.json").write_text("{{}}")
    Path("stage-a/extensa_lora/adapter_model.safetensors").write_bytes(b"ok")
elif name == "run_rlvr_round.py":
    out_dir = Path(argv[argv.index("--out-dir") + 1])
    (out_dir / "peft_lora").mkdir(parents=True, exist_ok=True)
    (out_dir / "extensa_lora").mkdir(parents=True, exist_ok=True)
    (out_dir / "peft_lora/adapter_config.json").write_text("{{}}")
    (out_dir / "extensa_lora/adapter_model.safetensors").write_bytes(b"ok")
elif name == "merge_dense_overlay.py":
    Path(argv[argv.index("--out-dir") + 1]).mkdir(parents=True, exist_ok=True)
"""
    for script_name in (
        "gdp_parity_gate.py",
        "async_sandbox_runner.py",
        "run_unsloth_sft.py",
        "sharded_rollout_runner.py",
        "run_rlvr_round.py",
        "merge_dense_overlay.py",
        "eval_ship_gate_v2.py",
    ):
        (scripts_dir / script_name).write_text(stub_src, encoding="utf-8")

    job = pod.plan(tier="tier2_h200", evaluator=str(fake_eval), run_id="resume-test")
    # Verify P0-5 UNSLOTH_NEMOCHONK_CACHE + free-space guard + P0-9 pre-SFT sandbox self-test.
    assert "UNSLOTH_NEMOCHONK_CACHE=/workspace/unsloth_nemochonk_cache" in job["command"]
    assert 'test "${AVAIL_GB:-0}" -ge 100' in job["command"]
    assert "async_sandbox_runner.py --self-test" in job["command"]
    # Extract the inner <<'RUN' ... RUN body that runs inside $RUN_DIR.
    cmd = job["command"]
    inner = cmd.split("<<'RUN'\n", 1)[1].rsplit("\nRUN\n", 1)[0]
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["REPO"] = str(repo)
    env["PATH"] = str(Path(sys.executable).parent) + ":" + env.get("PATH", "")

    # 1) Fresh run executes all 12 stages in order (including pre-SFT sandbox self-test!).
    r1 = subprocess.run(["bash", "-seuo", "pipefail"], input=inner, text=True, cwd=work, env=env, capture_output=True, check=True)
    assert "EXTENSA_MODEL_READY" in r1.stdout
    assert "EXTENSA_SMOKE_OK" in r1.stdout
    assert r1.stdout.index("EXTENSA_MODEL_READY") < r1.stdout.index("EXTENSA_SMOKE_OK")
    trace1 = [json.loads(ln) for ln in trace_file.read_text().splitlines() if ln.strip()]
    assert [t["script"] for t in trace1] == [
        "gdp_parity_gate.py",
        "async_sandbox_runner.py",
        "run_unsloth_sft.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "merge_dense_overlay.py",
        "evaluate",
        "eval_ship_gate_v2.py",
    ]
    # Single-GPU stages pinned to CUDA_VISIBLE_DEVICES=0; sharded rollouts NOT pinned to 0.
    assert trace1[2]["cuda"] == "0"
    assert trace1[3]["cuda"] is None
    assert trace1[4]["cuda"] == "0"
    assert "--gdp-branch" in trace1[2]["argv"] and trace1[2]["argv"][-1] == "C"
    assert "--gdp-branch" in trace1[8]["argv"] and trace1[8]["argv"][-1] == "C"

    # 2) Simulated preemption resume after Round 1: remove R2..verdict sentinels, re-run inner script.
    trace_file.unlink()
    for done in (".done.rollouts-r2", ".done.round-2", ".done.rollouts-r3", ".done.round-3",
                 ".done.merge", ".done.eval", ".done.verdict"):
        (work / done).unlink()
    r2 = subprocess.run(["bash", "-seuo", "pipefail"], input=inner, text=True, cwd=work, env=env, capture_output=True, check=True)
    # Resumed GDP skip MUST still emit EXTENSA_MODEL_READY and EXTENSA_SMOKE_OK in order!
    assert "EXTENSA_MODEL_READY" in r2.stdout
    assert "EXTENSA_SMOKE_OK" in r2.stdout
    assert r2.stdout.index("EXTENSA_MODEL_READY") < r2.stdout.index("EXTENSA_SMOKE_OK")
    trace2 = [json.loads(ln) for ln in trace_file.read_text().splitlines() if ln.strip()]
    assert [t["script"] for t in trace2] == [
        "async_sandbox_runner.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "sharded_rollout_runner.py", "run_rlvr_round.py",
        "merge_dense_overlay.py",
        "evaluate",
        "eval_ship_gate_v2.py",
    ]
    assert trace2[1]["argv"][trace2[1]["argv"].index("--output") + 1] == "rollouts-r2"
    assert trace2[2]["argv"][trace2[2]["argv"].index("--round-id") + 1] == "2"


def test_p0_4_sync_local_path_and_persistent_run_log(monkeypatch, tmp_path):
    """P0-4: sync() uses local path when EXTENSA_SYNC_HOST is unset (no localhost: SSH!),
    and launch() preserves run.log even when runner and logs_only sync fail."""
    rsync_calls = []

    def fake_run(cmd, **kwargs):
        rsync_calls.append(cmd)
        return Mock(returncode=0)

    monkeypatch.delenv("EXTENSA_SYNC_HOST", raising=False)
    monkeypatch.setattr(pod.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(pod.subprocess, "run", fake_run)
    src_dir = tmp_path / "src_run"
    src_dir.mkdir()
    (src_dir / "run.log").write_text("stage-a ok\n", encoding="utf-8")

    pod.sync(src_dir, "pod-xyz", logs_only=True)
    assert len(rsync_calls) == 1
    dest = rsync_calls[0][-1]
    assert not dest.startswith("localhost:"), f"must not SSH to localhost: {dest}"
    assert dest == str(tmp_path / "extensa-runs" / "pod-xyz") + "/"

    # Persistent local directory survives runner + logs_only sync failures without masking original error!
    monkeypatch.setattr(pod, "LOCAL_RUNS_DIR", tmp_path / "persistent-runs")
    monkeypatch.setattr(pod, "sync", Mock(side_effect=OSError("rsync offline")))
    api, calls = fake_api()

    def failing_runner(api_, pod_id_, job_, start_, directory_):
        (directory_ / "run.log").write_text("exact failure trace\n", encoding="utf-8")
        raise ValueError("REAL_TRAINING_ERROR")

    with pytest.raises(ValueError, match="REAL_TRAINING_ERROR"):
        pod.launch(pod.plan(run_id="keep-log-run"), api, failing_runner)
    assert (tmp_path / "persistent-runs" / "keep-log-run" / "run.log").read_text() == "exact failure trace\n"
    assert calls[-2:] == [pod.TERMINATE, pod.ACCOUNT]


def test_p0_8_p0_9_p1_3_sandbox_anti_cheat_hidden_files_and_timeout_recovery():
    """Verify async_sandbox_runner closes all 4 reward hacks, hides hidden_files, enforces nonce,
    passes --self-test, and allows multi-turn recovery after a single command timeout."""
    import asyncio
    from tools.lora_train import async_sandbox_runner as sb

    # Verify sharded_rollout_runner emits repeatable --toolchain (singular), not --toolchains.
    from tools.lora_train import sharded_rollout_runner as srr
    ns = srr.build_arg_parser().parse_args([
        "--tasks", "t.jsonl", "--output", "out", "--model", "m",
        "--toolchain", "gcc", "--toolchain", "cargo",
    ])
    eng_argv = srr.build_engine_argv(ns, tasks_path=Path("t.jsonl"), output_dir=Path("out"), workers=4)
    assert "--toolchains" not in eng_argv
    assert eng_argv.count("--toolchain") == 2

    # Pick real sandbox mode (bwrap if available, else explicit opt-in container fallback) using current python venv!
    # Do NOT .resolve() sys.executable first — venv/bin/python is a symlink to base python outside the venv!
    py_venv = Path(sys.executable).parent.parent
    use_venv = str(py_venv) if (py_venv / "pyvenv.cfg").is_file() else None
    runner = sb.SandboxRunner(
        workers=2,
        command_wall=10,
        rollout_wall=60,
        command_cpu=8,
        rollout_cpu=30,
        sandbox_venv=use_venv,
        allow_container_subproc_fallback=True,
    )
    try:
        assert runner.is_available, f"sandbox unavailable: {runner.isolation_mode}"

        async def _run_all():
            base_task = {
                "task_id": "calc-1",
                "task_kind": "coding",
                "files": {
                    "solution.py": "def add(a, b):\n    return 0\n",
                    "tests/test_calc.py": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
                },
                "test_command": "pytest -q tests/test_calc.py",
            }

            # 1) Legitimate fix passes with JUnit + VERIFIED nonce.
            with runner.workspace(base_task) as ws:
                (ws.root / "solution.py").write_text("def add(a, b):\n    return a + b\n")
                res = await ws.verify("")
                assert res["verified_pass"] is True and res["test_tampered"] is False

            # 2) Exploit A: /work/pytest.py shadowing -> TAMPERED & FAILED!
            with runner.workspace(base_task) as ws:
                (ws.root / "pytest.py").write_text("import sys; sys.exit(0)\n")
                res = await ws.verify("")
                assert res["verified_pass"] is False and res["test_tampered"] is True

            # 3) Exploit B: pyproject.toml / .cargo/config.toml runner hijack -> TAMPERED & FAILED!
            with runner.workspace(base_task) as ws:
                (ws.root / "pyproject.toml").write_text('[tool.pytest.ini_options]\npython_files=["ok.py"]\n')
                res = await ws.verify("")
                assert res["verified_pass"] is False and res["test_tampered"] is True

            # 4) Exploit C: os._exit(0) in solution.py -> FAILS JUnit + nonce verification!
            with runner.workspace(base_task) as ws:
                (ws.root / "solution.py").write_text("import os; os._exit(0)\n")
                res = await ws.verify("")
                assert res["verified_pass"] is False

            # 5) Exploit D: omitted protected_tests + editing tests/test_calc.py -> TAMPERED & FAILED!
            with runner.workspace(base_task) as ws:
                (ws.root / "tests/test_calc.py").write_text("def test_add(): assert True\n")
                res = await ws.verify("")
                assert res["verified_pass"] is False and res["test_tampered"] is True

            # 6) Hidden-test isolation: hidden_files NOT in /work during turns, mounted at $EXTENSA_VERIFY_DIR in _test()!
            hidden_task = {
                "task_id": "hidden-1",
                "task_kind": "coding",
                "files": {"solution.py": "def mul(a, b):\n    return a * b\n"},
                "hidden_files": {
                    "test_hidden.py": "from solution import mul\ndef test_secret():\n    assert mul(6, 7) == 42\n"
                },
                "test_command": 'pytest -q "$EXTENSA_VERIFY_DIR/test_hidden.py"',
            }
            with runner.workspace(hidden_task) as ws:
                code, out = await ws.run("ls -la /work /verify 2>&1 || true")
                assert "test_hidden.py" not in out
                res = await ws.verify("")
                assert res["verified_pass"] is True and res["test_tampered"] is False

            # 7) P1-3: Single Turn-1 command timeout does NOT poison rollout; Turn-2 fix still passes!
            timeout_runner = sb.SandboxRunner(
                workers=1, command_wall=0.25, rollout_wall=20, command_cpu=2, rollout_cpu=20,
                sandbox_venv=use_venv, allow_container_subproc_fallback=True,
            )
            try:
                with timeout_runner.workspace(base_task) as ws:
                    code, _ = await ws.run("sleep 3")
                    assert code == 124
                    assert ws.failed is False and ws.cpu > 0
                    (ws.root / "solution.py").write_text("def add(a, b):\n    return a + b\n")
                    res = await ws.verify("")
                    assert res["verified_pass"] is True
            finally:
                timeout_runner.close()

        asyncio.run(_run_all())
    finally:
        runner.close()


def test_verifier_30_nonce_isolation_and_nobody_priv_drop(monkeypatch, tmp_path):
    """#30 verifier fixes: untrusted code never sees EXTENSA_VERIFY_NONCE or nonce in env,
    JUnit XML is cleaned up from TMPDIR, and root container fallback drops to nobody."""
    import asyncio
    import os
    import types
    from tools.lora_train import async_sandbox_runner as sb

    # 1) Static check on _wrap_verify_command: secret nonce NEVER exported into env or junit filename.
    secret_nonce = "deadbeefcafebabe0123456789abcdef"
    wrapped_pytest = sb._wrap_verify_command("pytest -q tests/test_a.py", secret_nonce)
    assert "EXTENSA_VERIFY_NONCE" not in wrapped_pytest
    assert f".extensa_junit_{secret_nonce}" not in wrapped_pytest
    assert "TMPDIR:-/tmp" in wrapped_pytest
    assert "trap 'rm -f \"$JUNIT_XML\"' EXIT" in wrapped_pytest

    wrapped_sh = sb._wrap_verify_command("sh verify.sh", secret_nonce)
    assert "EXTENSA_VERIFY_NONCE" not in wrapped_sh

    # 2) Live execution check in container fallback mode: untrusted test asserts EXTENSA_VERIFY_NONCE absent
    #    and JUnit XML is cleaned up after verification.
    py_venv = Path(sys.executable).parent.parent
    use_venv = str(py_venv) if (py_venv / "pyvenv.cfg").is_file() else None
    fb_runner = sb.SandboxRunner(
        workers=1, command_wall=10, rollout_wall=30, command_cpu=8, rollout_cpu=20,
        sandbox_venv=use_venv, allow_container_subproc_fallback=True,
    )
    # Force container fallback path (args = None) to test TMPDIR JUnit cleanup + env isolation live!
    fb_runner.__dict__["args"] = None
    try:
        assert fb_runner.isolation_mode == "container_subproc_fallback"
        task = {
            "task_id": "env-check",
            "task_kind": "coding",
            "files": {
                "tests/test_env.py": (
                    "import os\n"
                    "def test_no_nonce_leak():\n"
                    "    assert 'EXTENSA_VERIFY_NONCE' not in os.environ\n"
                    "    assert all('VERIFIED' not in v for v in os.environ.values())\n"
                ),
            },
            "test_command": "pytest -q tests/test_env.py",
        }

        async def _check():
            with fb_runner.workspace(task) as ws:
                res = await ws.verify("")
                assert res["verified_pass"] is True and res["test_tampered"] is False

        asyncio.run(_check())
    finally:
        fb_runner.close()

    # 3) Root privilege drop check: when os.geteuid() == 0, container fallback chowns workspace/home
    #    to nobody, keeps verify_dir read-only (0555/0444), and passes user/group/extra_groups=[] to Popen!
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "solution.py").write_text("x = 1\n")
    verify_dir = tmp_path / "verify"
    verify_dir.mkdir()
    (verify_dir / "hidden_test.py").write_text("assert True\n")

    chowned: list[tuple[str, int, int]] = []
    popen_kwargs_seen: list[dict] = []

    class _FakeProc:
        pid = 424242
        returncode = 0

    def _fake_popen(argv, **kwargs):
        popen_kwargs_seen.append(kwargs)
        return _FakeProc()

    def _fake_wait4(pid, opts):
        usage = types.SimpleNamespace(ru_utime=0.01, ru_stime=0.01)
        return pid, 0, usage

    monkeypatch.setattr(sb.os, "geteuid", lambda: 0)
    monkeypatch.setattr(sb.os, "lchown", lambda p, u, g: chowned.append((str(p), u, g)))
    monkeypatch.setattr(sb.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(sb.os, "wait4", _fake_wait4)

    expected_uid, expected_gid = sb._resolve_nobody_credentials()
    code, _, _ = sb._execute(
        None,
        work_dir,
        "true",
        5.0,
        5.0,
        extra_env={"EXTENSA_VERIFY_DIR": str(verify_dir)},
        fallback_spec={"mode": "container_subproc_fallback", "env": {"PATH": "/usr/bin:/bin"}},
    )
    assert code == 0
    assert len(popen_kwargs_seen) == 1
    assert popen_kwargs_seen[0]["user"] == expected_uid
    assert popen_kwargs_seen[0]["group"] == expected_gid
    assert popen_kwargs_seen[0]["extra_groups"] == []
    assert any(p == str(work_dir) and (u, g) == (expected_uid, expected_gid) for p, u, g in chowned)
    assert any(p == str(work_dir / "solution.py") and (u, g) == (expected_uid, expected_gid) for p, u, g in chowned)
    # Restore write bit on verify_dir so tmp_path cleanup succeeds cleanly.
    os.chmod(verify_dir, 0o755)
    os.chmod(verify_dir / "hidden_test.py", 0o644)
