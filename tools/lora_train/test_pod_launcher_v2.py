"""Offline controller and CPU-only miniature Nano fixtures."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
    assert (job["smoke"] + 10) * job["max_hourly"] / 3600 <= 0.50
    subprocess.run(["bash", "-n"], input=job["command"], text=True, check=True)
    compile(job["command"].split("<<'PYTHON'\n")[1].split("\nPYTHON")[0], "pod", "exec")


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
    module = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.bfloat16)
    module.weight.data.copy_(weight)
    return module


def fixture(branch):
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
    model, checkpoint = fixture("B")
    if failure == "layout":
        model.model.layers[0].attention.in_proj.weight.data[0, 0] += 1
    compare = lambda *_: (torch.ones(1), torch.tensor([0.0 if failure == "forward" else 1.0]))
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
    proc = Mock(stdout=["EXTENSA_SMOKE_OK\n", "EXTENSA_SYNC\n", "EXTENSA_SYNC\n"])
    proc.wait.return_value = 124
    spawn, sync, timer = Mock(return_value=proc), Mock(), Mock()
    monkeypatch.setattr(pod.subprocess, "Popen", spawn)
    monkeypatch.setattr(pod, "sync", sync)
    monkeypatch.setattr(pod.signal, "setitimer", timer)
    monkeypatch.setattr(pod.time, "monotonic", lambda: 25)
    job = pod.plan()
    pod.run_remote(api, "ours", job, 0, tmp_path)
    assert sync.call_count == 3
    assert spawn.call_args.args[0][-1] == f"SOFT_SECONDS={job['soft'] - 25} bash -s"
    timer.assert_called_once_with(pod.signal.ITIMER_REAL, job["hard"] - 25)


@pytest.mark.parametrize("failure", ["encoding", "gradient", None])
def test_generated_smoke(monkeypatch, tmp_path, failure):
    driver = Mock()
    model = nn.Linear(1, 1)
    driver.load.return_value = (model, {})
    driver.encoding_pairs.return_value = [([1], [2 if failure == "encoding" else 1])]
    driver.attach.return_value = (model, torch.optim.SGD(model.parameters(), lr=0.1))
    driver.loss.side_effect = lambda m: m(torch.ones(1, 1)).sum()
    if failure == "gradient":
        model.weight.register_hook(lambda grad: grad * float("nan"))
    monkeypatch.setitem(sys.modules, "extensa_training", driver)
    monkeypatch.setattr(gdp, "gate", Mock(return_value=Mock(config={"target_modules": []}, reason="")))
    monkeypatch.setattr(torch.backends.cuda, "enable_cudnn_sdp", Mock())
    monkeypatch.setenv("RUNPOD_POD_ID", "ours")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / ".complete").touch()
    code = pod.plan()["command"].split("<<'PYTHON'\n")[1].split("\nPYTHON")[0]
    code = code.replace("/workspace", str(tmp_path))
    if failure:
        with pytest.raises((ValueError, RuntimeError), match="G-ENC|non-finite"):
            exec(code, {})  # noqa: S102 - offline test of our generated smoke script
        driver.train.assert_not_called()
    else:
        exec(code, {})  # noqa: S102 - offline test of our generated smoke script
        driver.train.assert_called_once()
    driver.prepare.assert_not_called()
    torch.backends.cuda.enable_cudnn_sdp.assert_called_with(False)
