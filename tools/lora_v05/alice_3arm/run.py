"""CPU preflight and single-process model-parallel ALICE stages."""

import argparse
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "alice"
sys.path.insert(0, str(TRAIN))
import common
import sanitize_adapter
from chat_encoding import encode_trajectory, load_tokenizer
from distillation import build_cpu_ple_device_map

ARMS = ("opsd", "dapo", "dpo")
ALPHAS = (32, 48, 64, 80)
LIMIT = {
    "opsd": 0.010,
    "dapo": 0.010,
    "dpo": 0.010,
    "rlvr": 0.010,
    "warm": 0.008,
}
# input, output dimensions from qwen4_moe/shape.hpp (gated Q)
SHAPES = {
    "q_proj": (2048, 8192),
    "k_proj": (2048, 512),
    "v_proj": (2048, 512),
    "o_proj": (4096, 2048),
}
FILES = ("adapter_config.json", "adapter_model.safetensors")
_CKPT_RE = re.compile(r"^ckpt-(\d+)$")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def geometry():
    expected = {}
    for module in common.expected_target_module_names():
        width, height = SHAPES[module.split(".")[-1]]
        for side, shape in (("A", (32, width)), ("B", (height, 32))):
            expected[f"base_model.model.{module}.lora_{side}.weight"] = shape
    return expected


def validate(folder, alpha=64):
    cfg = json.loads((folder / FILES[0]).read_text())
    require(
        cfg["peft_type"] == "LORA" and cfg["lora_alpha"] == alpha and alpha in ALPHAS,
        "wrong adapter scaling",
    )
    common.validate_adapter_config(dict(cfg, lora_alpha=64))
    require(
        cfg.get("bias", "none") == "none"
        and not any(
            cfg.get(k)
            for k in (
                "use_dora",
                "use_qalora",
                "use_bdlora",
                "fan_in_fan_out",
                "lora_bias",
                "rank_pattern",
                "alpha_pattern",
                "modules_to_save",
                "lora_dropout",
            )
        ),
        "unsupported PEFT option",
    )
    tensors, _ = common.load_safetensors_f32(folder / FILES[1])
    require(
        {k: v.shape for k, v in tensors.items()} == geometry(),
        "wrong Qwen4 keys or projection dimensions",
    )
    require(all(np.isfinite(v).all() for v in tensors.values()), "nonfinite adapter")
    return tensors


def latest_checkpoint(stage_dir: Path) -> Path:
    """Return the highest-step ckpt-XXXXX directory containing adapter weights."""
    candidates = []
    if stage_dir.is_dir():
        for entry in stage_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _CKPT_RE.match(entry.name)
            if m and (entry / FILES[1]).is_file():
                candidates.append((int(m.group(1)), entry))
    require(bool(candidates), f"no ckpt-XXXXX directory found in {stage_dir}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def export(src, dest, alpha=64):
    tensors = validate(src)
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(common.build_peft_config_dict(), lora_alpha=alpha)
    (dest / FILES[0]).write_text(json.dumps(cfg, indent=2) + "\n")
    common.save_safetensors(
        dest / FILES[1], tensors, dtype="BF16", metadata={"format": "pt"}
    )
    validate(dest, alpha)
    scan = sanitize_adapter.scan_path(dest, fix=True, check_lora_spec=(alpha == 64))
    require(scan["passed"], f"sanitize_adapter failed for {dest.name}: {scan}")


def _run_with_signal_forwarding(cmd):
    """Run a child trainer process and forward USR1/TERM so it writes an atomic checkpoint."""
    proc = subprocess.Popen([str(c) for c in cmd])
    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _forward(signum, _frame):
        if proc.poll() is None:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

    signal.signal(signal.SIGUSR1, _forward)
    signal.signal(signal.SIGTERM, _forward)
    try:
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGUSR1, prev_usr1)
        signal.signal(signal.SIGTERM, prev_term)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, [str(c) for c in cmd])


def rows(path):
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(data, f"empty {path.name}")
    return data


def messages_valid(messages):
    return (
        isinstance(messages, list)
        and all(
            isinstance(m, dict)
            and m.get("role") in {"system", "user", "assistant", "tool", "developer"}
            for m in messages
        )
        and any(m["role"] == "assistant" for m in messages)
    )


def prepare(data, target):
    pairs = data / "dpo_pairs.jsonl"
    groups = data / "grpo_groups.jsonl"
    ids = set()
    for pair in rows(pairs):
        require(pair.get("source") != "canary", "canary training pair")
        ids.add(pair["task_id"])
        require(
            pair["effort"] in common.EFFORTS
            and messages_valid(pair["chosen"])
            and messages_valid(pair["rejected"]),
            "invalid pair",
        )
    mixed = []
    for group in rows(groups):
        require(group.get("source") != "canary", "canary training group")
        ids.add(group["task_id"])
        trajs = group["trajectories"]
        rewards = [t["v_exec"] for t in trajs]
        require(
            group["effort"] in common.EFFORTS
            and all(messages_valid(t["messages"]) for t in trajs)
            and set(rewards) <= {0, 1},
            "invalid verifier group",
        )
        if len(set(rewards)) < 2:
            continue
        mean = sum(rewards) / len(rewards)
        for t in trajs:
            t["advantage"] = t["v_exec"] - mean
        mixed.append(json.dumps(group))
    require(mixed, "no mixed pass/fail groups")
    target.write_text("\n".join(mixed) + "\n")
    probe_file = data / "probes.jsonl"
    if not probe_file.exists():
        print(
            "Using small bundled smoke probes. Supply probes.jsonl for representative measurements."
        )
        probe_file = HERE / "probes.jsonl"
    probes = rows(probe_file)
    for p in probes:
        require(
            p["task_id"] not in ids
            and messages_valid(p["messages"])
            and p["effort"] in common.EFFORTS,
            "invalid or overlapping probe",
        )
    return pairs, probes


def _validate_stage_metrics(stage, stage_dir):
    metrics_file = stage_dir / "metrics.jsonl"
    if not metrics_file.is_file():
        return
    metrics = rows(metrics_file)
    limit = LIMIT.get(stage, 0.010)
    if stage == "opsd":
        for m in metrics:
            val = m.get("clipped_forward_kl", m.get("loss"))
            require(val is not None and math.isfinite(float(val)), "nonfinite OPSD metric")
            kl = m.get("unprivileged_base_kl", m.get("base_kl", m.get("kl")))
            if kl is not None:
                require(0.0 <= float(kl) <= limit, f"OPSD KL gate failed: {kl}")
    else:
        require(
            all(
                math.isfinite(m["loss"]) and 0 <= m["kl"] <= limit
                for m in metrics
            ),
            f"{stage} training gate failed",
        )


def _finalize_stage_export(stage, stage_dir):
    """Sanitize latest ckpt-XXXXX and export canonical 13.1 MiB BF16 adapter to final/."""
    _validate_stage_metrics(stage, stage_dir)
    last = latest_checkpoint(stage_dir)
    scan_ckpt = sanitize_adapter.scan_path(last, fix=True, check_lora_spec=True)
    require(scan_ckpt["passed"], f"sanitize_adapter failed on {last.name}: {scan_ckpt}")
    export(last, stage_dir / "final", 64)


def train(stage, model, pairs, groups, out, pi, dry):
    if stage == "opsd":
        data = Path(os.environ.get("OPSD_DATA", str(pairs.parent / "opsd_reflections.jsonl")))
        cmd = [
            sys.executable,
            TRAIN / "train_opsd.py",
            "--data",
            data,
            "--model-dir",
            model,
            "--out-dir",
            out / "opsd",
            "--tau",
            os.environ.get("OPSD_TAU", "5.0"),
            "--kl-chunk-tokens",
            "128",
            "--vocab-size",
            "248320",
            "--max-seq-len",
            "16384",
            "--fail-on-stop",
        ]
        if dry:
            output = subprocess.check_output(cmd + ["--dry-run-vram"], text=True)
            plan, offset = json.JSONDecoder().raw_decode(output)
            vram = json.loads(output[offset:])
            require(
                plan["teacher_generates"] is False and vram["memory_check"] == "PASS",
                "bad OPSD preflight",
            )
            print("opsd validated")
            return
        (out / "opsd").mkdir(parents=True, exist_ok=True)
        _run_with_signal_forwarding(cmd)
        _finalize_stage_export("opsd", out / "opsd")
        return

    if stage == "dapo":
        cmd = [
            sys.executable,
            TRAIN / "train_drgrpo_challenger.py",
            "--data",
            groups,
            "--model-dir",
            model,
            "--out-dir",
            out / "dapo",
            "--fail-on-stop",
            "--max-seq-len",
            "16384",
            "--global-batch",
            "24",
            "--kl-chunk",
            "128",
            "--thinking-lambda",
            "0.0001",
            "--lr",
            "2.0e-5",
            "--target-kl",
            "0.006",
            "--kl-ceiling",
            "0.010",
        ]
        if dry:
            plan = json.loads(subprocess.check_output(cmd + ["--dry-run"], text=True))
            common.validate_adapter_config(plan["peft_config"])
            require(
                plan["target_pair_count"] == 40
                and plan["thinking_lambda"] == 0.0001
                and plan["global_batch"] == 24
                and plan["max_seq_len"] == 16384
                and plan["kl_ceiling"] == LIMIT["dapo"],
                "bad DAPO plan",
            )
            print("dapo validated")
            return
        (out / "dapo").mkdir(parents=True, exist_ok=True)
        _run_with_signal_forwarding(cmd)
        _finalize_stage_export("dapo", out / "dapo")
        return

    if stage == "dpo":
        # Arm C: Fixed EntroPO-DPO+RPO (replaces broken QAT in the 3-arm sweep).
        cmd = [
            sys.executable,
            TRAIN / "train_entropo_dpo.py",
            "--model-dir",
            model,
            "--data",
            pairs,
            "--out-dir",
            out / "dpo",
            "--fail-on-stop",
            "--beta-dpo",
            "4.0",
            "--alpha-rpo",
            "0.25",
            "--lambda-h",
            "0.01",
            "--lr",
            "1.5e-5",
            "--target-kl",
            "0.006",
            "--kl-ceiling",
            "0.010",
            "--global-batch",
            "16",
            "--epochs",
            "1.5",
            "--max-seq-len",
            "16384",
            "--kl-chunk",
            "128",
        ]
        if dry:
            plan = json.loads(subprocess.check_output(cmd + ["--dry-run"], text=True))
            common.validate_adapter_config(plan["peft_config"])
            require(
                plan["target_pair_count"] == 40
                and plan["global_batch"] == 16
                and plan["max_seq_len"] == 16384
                and plan["kl_ceiling"] == LIMIT["dpo"],
                "bad DPO plan",
            )
            print("dpo validated")
            return
        (out / "dpo").mkdir(parents=True, exist_ok=True)
        _run_with_signal_forwarding(cmd)
        _finalize_stage_export("dpo", out / "dpo")
        return

    rl = stage == "rlvr"
    warm = stage == "warm"
    script = "train_drgrpo_challenger.py" if rl else "train_entropo_dpo.py"
    cmd = [
        sys.executable,
        TRAIN / script,
        "--model-dir",
        model,
        "--data",
        groups if rl else pairs,
        "--out-dir",
        out / stage,
        "--fail-on-stop",
        "--max-seq-len",
        "16384",
        "--global-batch",
        "24" if rl else "16",
        "--kl-chunk",
        "128",
        "--lr",
        "3e-6" if warm else "5e-6",
        "--target-kl",
        "0.005" if warm else "0.006",
        "--kl-ceiling",
        "0.008" if warm else "0.010",
    ]
    if rl:
        cmd += [
            "--init-adapter",
            out / "dpo" / "final",
            "--trl-logps",
            "--l-const",
            "4096",
            "--thinking-lambda",
            "0.0001",
        ]
    else:
        cmd += ["--epochs", "1"]
    if warm:
        require(pi is not None, "PI_ADAPTER is required for warm stage")
        cmd += ["--init-adapter", pi]
    if dry:
        plan = json.loads(subprocess.check_output(cmd + ["--dry-run"], text=True))
        common.validate_adapter_config(plan["peft_config"])
        require(
            plan["target_pair_count"] == 40
            and plan["kl_ceiling"] == LIMIT.get(stage, 0.010),
            "bad training plan",
        )
        print(stage, "validated")
        return
    (out / stage).mkdir(parents=True, exist_ok=True)
    _run_with_signal_forwarding(cmd)
    _finalize_stage_export(stage, out / stage)


def run_gate0(model, data, pairs, groups, out):
    """Mandatory 5-min real-GPU Gate-0 check before launching parallel arms."""
    for arm in ARMS:
        train(arm, model, pairs, groups, out, None, True)
    trajectories = data / "trajectories.jsonl"
    require(trajectories.is_file(), f"missing {trajectories.name} for Gate-0 encoding check")
    _run_with_signal_forwarding([
        sys.executable,
        TRAIN / "chat_encoding.py",
        "--model-dir",
        model,
        "--trajectories",
        trajectories,
        "-n",
        "4",
    ])
    smoke_dir = out / "gate0" / "smoke_dpo"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    _run_with_signal_forwarding([
        sys.executable,
        TRAIN / "train_entropo_dpo.py",
        "--model-dir",
        model,
        "--data",
        pairs,
        "--out-dir",
        smoke_dir,
        "--max-pairs",
        "1",
        "--global-batch",
        "1",
        "--epochs",
        "1",
        "--max-seq-len",
        "16384",
        "--kl-chunk",
        "128",
        "--save-every",
        "1",
    ])
    ckpt = latest_checkpoint(smoke_dir)
    tensors = validate(ckpt)
    has_nonzero_b = any(
        bool(np.any(val != 0.0)) for name, val in tensors.items() if ".lora_B." in name
    )
    require(has_nonzero_b, "Gate-0 1-step smoke check produced zero LoRA B updates (gradient flow broken)")
    print("gate0 passed (encoding parity + 1-step real-GPU gradient check)")


def measure(model, batches):
    import torch
    from torch.nn.functional import log_softmax

    total = tokens = 0
    for ids, mask in batches:
        with model.disable_adapter():
            base = model(input_ids=ids, use_cache=False).logits[0, :-1]
        policy = model(input_ids=ids, use_cache=False).logits[0, :-1]
        for idx in mask.to(policy.device).split(128):
            p = log_softmax(base[idx].float(), -1)
            q = log_softmax(policy[idx].float(), -1)
            total += (p.exp() * (p - q)).sum().item()
            tokens += idx.numel()
        del base, policy
    # Fixed-length greedy generation, warm up once. Include prompt processing.
    prompt = batches[0][0][:, :64]

    def decode():
        return model.generate(
            prompt,
            do_sample=False,
            min_new_tokens=32,
            max_new_tokens=32,
            use_cache=True,
        )

    decode()
    for i in range(2):
        torch.cuda.synchronize(i)
    start = time.perf_counter()
    for _ in range(3):
        decode()
    for i in range(2):
        torch.cuda.synchronize(i)
    return total / tokens, 96 / (time.perf_counter() - start)


def compare(out, benchmark, arms=None):
    dest = out / "sweep"
    dest.mkdir(parents=True, exist_ok=True)
    if arms is None:
        three_arm = [(lbl, stg) for lbl, stg in [("A", "opsd"), ("B", "dapo"), ("C", "dpo")] if (out / stg / "final").is_dir()]
        legacy = [(lbl, stg) for lbl, stg in [("A", "rlvr"), ("B", "warm")] if (out / stg / "final").is_dir()]
        arms = three_arm or legacy
    require(bool(arms), "no finalized arm adapters found under OUT_DIR")
    with (dest / "comparison.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            [
                "arm",
                "alpha",
                "base_kl_nats_per_token",
                "hf_tokens_per_s",
                "eligible",
                "adapter",
            ]
        )
        for arm, stage in arms:
            for alpha in ALPHAS:
                path = dest / f"{arm}-{alpha}"
                export(out / stage / "final", path, alpha)
                kl, speed = benchmark(path)
                require(
                    math.isfinite(kl) and math.isfinite(speed) and speed > 0,
                    "invalid sweep measurement",
                )
                table.writerow(
                    [
                        arm,
                        alpha,
                        f"{kl:.9f}",
                        f"{speed:.3f}",
                        kl <= LIMIT[stage],
                        path.name,
                    ]
                )
                stream.flush()


def sweep(model_dir, probes, out):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(model_dir)
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map=build_cpu_ple_device_map(model_dir),
        low_cpu_mem_usage=True,
    )
    batches = []
    for p in probes:
        ids, labels = encode_trajectory(
            tok, p["messages"], p.get("tools"), p["effort"], max_len=1024
        )
        mask = torch.tensor(
            [i for i, t in enumerate(labels[1:]) if t != -100], dtype=torch.long
        )
        require(mask.numel(), "probe has no assistant tokens")
        batches.append((torch.tensor([ids], device=base.device), mask))

    @torch.inference_mode()
    def benchmark(path):
        model = PeftModel.from_pretrained(base, str(path)).eval()
        result = measure(model, batches)
        model.unload()
        return result

    compare(out, benchmark)


def check_bundle():
    script = HERE / "job.slurm"
    for path in (script, HERE / "submit.sh"):
        subprocess.run(["bash", "-n", path], check=True)
    script_text = script.read_text()
    directives = [
        line for line in script_text.splitlines() if line.startswith("#SBATCH")
    ]
    require(
        all(re.fullmatch(r"#SBATCH --[a-z-]+=[\w%:,@.-]+", x) for x in directives),
        "invalid SBATCH line",
    )
    require(
        {
            "#SBATCH --gres=gpu:a100:2",
            "#SBATCH --mail-type=END,FAIL",
            "#SBATCH --signal=B:USR1@180",
        }
        <= set(directives),
        "missing resources, signal, or alerts",
    )
    require(
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in script_text
        and "conda activate" in script_text,
        "job.slurm missing conda activation or expandable_segments",
    )
    for path in HERE.iterdir():
        if path.is_file():
            require(
                not re.search(
                    r"/(?:home|Users|scratch|data)/[\w.-]+/|(?:\d{1,3}\.){3}\d{1,3}\b",
                    path.read_text(),
                ),
                "private path or address",
            )


def _validate_pi_adapter(pi: Path) -> None:
    require(
        "license: apache-2.0" in (pi / "README.md").read_text().lower(),
        "check pi-adapted model card",
    )
    validate(pi)


def execute(stage=None):
    data, model, out = [
        Path(os.environ[k]).resolve()
        for k in ("DATA_DIR", "MODEL_DIR", "OUT_DIR")
    ]
    require(
        (model / "config.json").is_file()
        and all(
            (model / "tokenizer-compat" / f).is_file()
            for f in ("tokenizer.json", "chat_template.jinja")
        ),
        "missing base or tokenizer-compat",
    )
    config = json.loads((model / "config.json").read_text())
    require(
        not config.get("quantization_config") and any(model.glob("model*.safetensors")),
        "need unquantized Qwen4 base weights",
    )
    pi_raw = os.environ.get("PI_ADAPTER", "").strip()
    pi = Path(pi_raw).resolve() if pi_raw else None
    if stage == "warm":
        require(pi is not None, "PI_ADAPTER must be set for stage=warm")
        _validate_pi_adapter(pi)
    with tempfile.TemporaryDirectory() as tmp:
        groups = Path(tmp) / "binary.jsonl"
        pairs, probes = prepare(data, groups)
        if stage is None:
            require(
                not any((out / s).exists() for s in (*ARMS, "gate0", "sweep")),
                "use a fresh OUT_DIR",
            )
            for name in ARMS:
                train(name, model, pairs, groups, out, None, True)
            if pi is not None:
                _validate_pi_adapter(pi)
                train("warm", model, pairs, groups, out, pi, True)
        elif stage == "gate0":
            run_gate0(model, data, pairs, groups, out)
        elif stage == "sweep":
            sweep(model, probes, out)
        else:
            if stage == "warm":
                canonical_pi = Path(tmp) / "canonical"
                export(pi, canonical_pi, 64)
                pi = canonical_pi
            train(stage, model, pairs, groups, out, pi, False)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pi = root / "pi"
        pi.mkdir()
        (pi / FILES[0]).write_text(json.dumps(common.build_peft_config_dict()))
        common.save_safetensors(
            pi / FILES[1], {k: np.zeros(v, np.float32) for k, v in geometry().items()}, dtype="BF16"
        )
        (pi / "README.md").write_text("license: apache-2.0")
        (root / "tokenizer-compat").mkdir()
        for f in (
            "config.json",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/chat_template.jinja",
        ):
            (root / f).touch()
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").touch()
        sample = {
            "task_id": "training",
            "effort": "low",
            "messages": [{"role": "assistant", "content": "yes"}],
        }
        (root / "dpo_pairs.jsonl").write_text(
            json.dumps(
                dict(
                    sample,
                    chosen=sample["messages"],
                    rejected=[{"role": "assistant", "content": "no"}],
                )
            )
        )
        (root / "grpo_groups.jsonl").write_text(
            json.dumps(
                dict(sample, trajectories=[dict(sample, v_exec=r) for r in (0, 1)])
            )
        )
        (root / "opsd_reflections.jsonl").write_text(json.dumps(dict(
            sample,
            reference_fix={"verified": True, "content": "fixed"},
        )) + "\n")
        (root / "trajectories.jsonl").write_text(json.dumps(sample) + "\n")
        (root / "probes.jsonl").write_text(json.dumps(dict(sample, task_id="probe")))
        # Exercise the actual submitter WITHOUT PI_ADAPTER (verifying non-warm decoupling).
        fake = root / "sbatch"
        fake.write_text("""#!/bin/bash
echo "$*" >> "$OUT_DIR/calls"
echo "$(wc -l < "$OUT_DIR/calls");test"
""")
        fake.chmod(0o700)
        env = {k: v for k, v in os.environ.items() if k != "PI_ADAPTER"}
        env.update(
            DATA_DIR=tmp,
            MODEL_DIR=tmp,
            OUT_DIR=tmp,
            PATH=tmp + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        )
        subprocess.run(["bash", HERE / "submit.sh"], env=env, check=True)
        calls = (root / "calls").read_text().splitlines()
        require(
            len(calls) == 4
            and calls[0].endswith(" gate0")
            and "--dependency" not in calls[0]
            and "--time=00:15:00" in calls[0]
            and all(
                call.endswith(" " + name) and "--dependency=afterok:1 " in call
                for name, call in zip(("opsd", "dapo", "dpo"), calls[1:])
            ),
            f"bad parallel Gate-0 Slurm graph: {calls}",
        )
        # Verify latest_checkpoint picks highest ckpt-XXXXX and export writes canonical BF16 (~13.1 MiB).
        stage_mock = root / "opsd"
        export(pi, stage_mock / "ckpt-00010", 64)
        export(pi, stage_mock / "ckpt-00040", 64)
        require(latest_checkpoint(stage_mock).name == "ckpt-00040", "wrong latest checkpoint")
        export(latest_checkpoint(stage_mock), stage_mock / "final", 64)
        hdr, _ = common.read_safetensors_header(stage_mock / "final" / FILES[1])
        dtypes = {v["dtype"] for k, v in hdr.items() if k != "__metadata__"}
        require(dtypes == {"BF16"}, f"expected canonical BF16 export, got {dtypes}")
        bf16_size = (stage_mock / "final" / FILES[1]).stat().st_size
        require(13_500_000 <= bf16_size <= 14_200_000, f"unexpected BF16 size: {bf16_size}")

        for stage in ("dapo", "dpo"):
            export(pi, root / stage / "final", 64)
        compare(root, lambda path: (0.009, 1.0))
        with (root / "sweep/comparison.csv").open() as f:
            table = list(csv.DictReader(f))
        require(
            len(table) == 12 and all(x["eligible"] == "True" for x in table),
            f"bad 3-arm KL sweep table: {len(table)}",
        )
        (pi / FILES[0]).write_text(
            json.dumps(dict(common.build_peft_config_dict(), use_dora=True))
        )
        try:
            validate(pi)
        except ValueError:
            pass
        else:
            raise ValueError("accepted DoRA")
    print("CPU self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument(
        "--stage",
        choices=("gate0", "opsd", "dapo", "dpo", "rlvr", "warm", "sweep"),
    )
    mode.add_argument(
        "--arm",
        choices=("opsd", "dapo", "dpo"),
        help="Run one of the 3 parallel training arms; equivalent to --stage",
    )
    args = parser.parse_args()
    check_bundle()
    if args.self_test:
        self_test()
    else:
        execute(args.arm or args.stage)
