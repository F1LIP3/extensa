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


@pytest.mark.parametrize("tier,count,cpus", [("tier1b", 1, 96), ("tier2", 4, 128), ("tier3", 4, 256)])
def test_plan(tier, count, cpus):
    job = pod.plan(tier, "image:v2", "cache", max_hourly=40)
    spec = job["payload"]["variables"]["input"]
    assert (spec["gpuCount"], spec["minVcpuCount"]) == (count, cpus)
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
    assert job["payload"]["variables"]["input"]["minVcpuCount"] == 128
    assert job["command"] == pod.plan()["command"]
    with pytest.raises(ValueError):
        pod.plan(minutes=18)


def fake_api(cpus=128, balance=100, busy=False, rate=11):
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


@pytest.mark.parametrize("args", [{"cpus": 127}, {"rate": 13}, {}])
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
        module.scaling = {"default": 8.0}
    optimizer = torch.optim.AdamW(model.parameters())
    handles = plan.install(model, optimizer)
    assert len(handles) == 2
    plan.save(model, tmp_path)
    header, _ = gdp.exporter.read_safetensors_header(tmp_path / "adapter_model.safetensors")
    key = "base_model.model.layers.0.attention.in_proj.lora_B.weight"
    assert header[key]["shape"] == [layout.cutoff, 16]
    assert len(header) == 4
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["use_rslora"] and cfg["lora_alpha"] == 32
    att.in_proj.scaling["default"] = 2.0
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
    assert base.config["r"] == 16 and base.config["lora_alpha"] == 32 and base.config["use_rslora"]
    assert set(base.config["rank_pattern"].values()) == {32}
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
    with pytest.raises(pod.NoCapacity, match="128 total vCPUs"):
        pod.launch(pod.plan(), api)
    assert api.call_count == 2


def test_pipeline_argv():
    job = pod.plan(hf_secret=True)
    spec = job["payload"]["variables"]["input"]
    assert spec["env"] == [{"key": "HF_TOKEN", "value": "{{ RUNPOD_SECRET_hf }}"}]
    gdp_cmd, sft, rollout, rlvr, evaluate, verdict = job["argv"]
    assert [Path(cmd[2]).name for cmd in (gdp_cmd,sft,rollout,rlvr,verdict)] == [
        "gdp_parity_gate.py","run_unsloth_sft.py","batched_rollout_engine.py","run_rlvr_round.py","eval_ship_gate_v2.py"]
    assert gdp_cmd[5:7] == ["--allow-gdp", "auto"]
    assert sft[-4:] == rlvr[-4:] == ["--rank","16","--alpha","32"]
    assert rollout[5:7] == ["--model","stage-a/unsloth_raw"]
    assert rollout[9:11] == ["--output","rollouts"]
    assert rlvr[7:13] == ["--rollouts-dir","rollouts","--init-adapter","stage-a/unsloth_raw","--init-lora-scale","1.0"]
    assert evaluate[2] == "round-1/extensa_lora"
    assert verdict[3:7] == ["--gate","full_ship","--scale","1.0"]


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
    adapter-plan.json) to the SFT and RLVR stages, which only take it as flags."""
    command = pod.plan()["command"]
    assert 'json.load(open("adapter-plan.json"))["layouts"]' in command
    assert "GDP_ARGS=(--allow-gdp --gdp-branch" in command
    assert command.count('"${GDP_ARGS[@]}"') == 2
    sft_line = next(l for l in command.splitlines() if "run_unsloth_sft" in l)
    rlvr_line = next(l for l in command.splitlines() if "run_rlvr_round" in l)
    assert sft_line.endswith('"${GDP_ARGS[@]}"') and rlvr_line.endswith('"${GDP_ARGS[@]}"')
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)


def test_integrated_parsers(monkeypatch):
    """Stop immediately after each real CLI parses the dry-run argv, before model or file I/O."""
    import argparse
    import runpy
    commands = [cmd for cmd in pod.plan()["argv"] if cmd[0] == "python"]
    if not all(Path(cmd[2]).is_file() for cmd in commands):
        pytest.skip("sibling lane CLIs are tested after integration")
    parse = argparse.ArgumentParser.parse_args

    class Parsed(Exception):
        pass

    def stop_after_parse(parser, *args, **kwargs):
        parse(parser, *args, **kwargs)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parse)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    for cmd in commands:
        monkeypatch.setattr(sys, "argv", cmd[2:])
        with pytest.raises(Parsed):
            runpy.run_path(cmd[2], run_name="__main__")
