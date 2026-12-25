"""CPU preflight and single-process model-parallel ALICE stages."""

import argparse
import csv
import json
import math
import os
import re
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
from chat_encoding import encode_trajectory, load_tokenizer

ALPHAS = (32, 48, 64, 80)
LIMIT = {"rlvr": 0.010, "warm": 0.008}
# input, output dimensions from qwen4_moe/shape.hpp (gated Q)
SHAPES = {
    "q_proj": (2048, 8192),
    "k_proj": (2048, 512),
    "v_proj": (2048, 512),
    "o_proj": (4096, 2048),
}
FILES = ("adapter_config.json", "adapter_model.safetensors")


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


def export(src, dest, alpha):
    tensors = validate(src)
    dest.mkdir(parents=True)
    cfg = dict(common.build_peft_config_dict(), lora_alpha=alpha)
    (dest / FILES[0]).write_text(json.dumps(cfg, indent=2) + "\n")
    common.save_safetensors(
        dest / FILES[1], tensors, dtype="F32", metadata={"format": "pt"}
    )
    validate(dest, alpha)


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


def train(stage, model, pairs, groups, out, pi, dry):
    if stage in {"opsd", "dapo", "qat"}:
        if stage == "opsd":
            script = "train_opsd.py"
            data = Path(os.environ.get("OPSD_DATA", str(pairs.parent / "opsd_reflections.jsonl")))
            cmd = [sys.executable, TRAIN / script, "--data", data, "--model-dir", model,
                   "--out-dir", out / "opsd", "--kl-chunk-tokens", "128"]
            if dry:
                cmd += ["--dry-run-vram"]
        elif stage == "qat":
            script = "train_qat_distill.py"
            data = Path(os.environ.get("QAT_DATA", str(groups)))
            cmd = [sys.executable, TRAIN / script, "--data", data, "--model-dir", model,
                   "--out-dir", out / "qat", "--coef", "0.5", "--temperature", "1.0",
                   "--kl-chunk-tokens", "128"]
            if dry:
                cmd += ["--dry-run"]
        else:
            script = "train_drgrpo_challenger.py"
            data = groups
            cmd = [sys.executable, TRAIN / script, "--data", data, "--model-dir", model,
                   "--out-dir", out / "dapo", "--fail-on-stop", "--max-seq-len", "4096",
                   "--global-batch", "8", "--thinking-lambda", "0.0001",
                   "--target-kl", "0.006", "--kl-ceiling", "0.010"]
            if dry:
                cmd += ["--dry-run"]
        if dry:
            output = subprocess.check_output(cmd, text=True)
            if stage == "opsd":
                plan, offset = json.JSONDecoder().raw_decode(output)
                vram = json.loads(output[offset:])
                require(plan["teacher_generates"] is False and vram["memory_check"] == "PASS", "bad OPSD preflight")
            elif stage == "qat":
                plan = json.loads(output)
                require(plan["temperature_squared_multiplier"] is False and plan["ddp_smoke_test"]["steps"] == 2,
                        "bad QAT preflight")
            else:
                plan = json.loads(output)
                require(plan["thinking_lambda"] == 0.0001, "bad DAPO plan")
            print(stage, "validated")
            return
        (out / stage).mkdir(parents=True)
        if stage == "qat":
            subprocess.run([sys.executable, TRAIN / "train_qat_distill.py", "--data", data,
                            "--model-dir", model, "--out-dir", out / "qat", "--ddp-smoke-test"], check=True)
        subprocess.run(cmd, check=True)
        if stage in {"opsd", "qat"}:
            adapter_dir = out / stage / f"ckpt-{0:05d}"
            if adapter_dir.exists():
                sanitize_adapter.scan_path(adapter_dir, fix=False, check_lora_spec=True)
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
        "4096",
        "--global-batch",
        "8",
        "--lr",
        "3e-6" if warm else "5e-6" if rl else "1.5e-5",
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
        ]
    else:
        cmd += ["--epochs", "1"]
    if warm:
        cmd += ["--init-adapter", pi]
    if rl:
        cmd += ["--thinking-lambda", "0.0001"]
    if dry:
        plan = json.loads(subprocess.check_output(cmd + ["--dry-run"]))
        common.validate_adapter_config(plan["peft_config"])
        require(
            plan["target_pair_count"] == 40
            and plan["kl_ceiling"] == LIMIT.get(stage, 0.01),
            "bad training plan",
        )
        print(stage, "validated")
        return
    (out / stage).mkdir(parents=True)
    subprocess.run(cmd, check=True)
    metrics = rows(out / stage / "metrics.jsonl")
    require(
        all(
            math.isfinite(m["loss"]) and 0 <= m["kl"] <= LIMIT.get(stage, 0.01)
            for m in metrics
        ),
        "training gate failed",
    )
    last = out / stage / f"ckpt-{metrics[-1]['step']:05d}"
    export(last, out / stage / "final", 64)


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


def compare(out, benchmark):
    dest = out / "sweep"
    dest.mkdir()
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
        for arm, stage in [("A", "rlvr"), ("B", "warm")]:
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
        device_map="balanced",
        max_memory={0: "72GiB", 1: "72GiB", "cpu": "140GiB"},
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
    directives = [
        line for line in script.read_text().splitlines() if line.startswith("#SBATCH")
    ]
    require(
        all(re.fullmatch(r"#SBATCH --[a-z-]+=[\w%:,.-]+", x) for x in directives),
        "invalid SBATCH line",
    )
    require(
        {"#SBATCH --gres=gpu:a100:2", "#SBATCH --mail-type=END,FAIL"}
        <= set(directives),
        "missing resources or alerts",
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


def execute(stage=None):
    data, model, pi, out = [
        Path(os.environ[k]).resolve()
        for k in ("DATA_DIR", "MODEL_DIR", "PI_ADAPTER", "OUT_DIR")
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
    require(
        "license: apache-2.0" in (pi / "README.md").read_text().lower(),
        "check pi-adapted model card",
    )
    validate(pi)
    with tempfile.TemporaryDirectory() as tmp:
        groups = Path(tmp) / "binary.jsonl"
        pairs, probes = prepare(data, groups)
        if stage is None:
            require(
                not any((out / s).exists() for s in ("dpo", "rlvr", "warm", "sweep")),
                "use a fresh OUT_DIR",
            )
            for name in ("dpo", "rlvr", "warm"):
                train(name, model, pairs, groups, out, pi, True)
            train("opsd", model, pairs, groups, out, pi, True)
            train("dapo", model, pairs, groups, out, pi, True)
            train("qat", model, pairs, groups, out, pi, True)
        elif stage == "sweep":
            sweep(model, probes, out)
        else:
            if stage == "warm":
                pi = Path(tmp) / "canonical"
                export(Path(os.environ["PI_ADAPTER"]), pi, 64)
            train(stage, model, pairs, groups, out, pi, False)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pi = root / "pi"
        pi.mkdir()
        (pi / FILES[0]).write_text(json.dumps(common.build_peft_config_dict()))
        common.save_safetensors(
            pi / FILES[1], {k: np.zeros(v, np.float32) for k, v in geometry().items()}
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
        # Exercise the actual submitter using a local sbatch stand-in.
        fake = root / "sbatch"
        fake.write_text("""#!/bin/bash
echo "$*" >> "$OUT_DIR/calls"
echo "$(wc -l < "$OUT_DIR/calls");test"
""")
        fake.chmod(0o700)
        env = dict(
            os.environ,
            DATA_DIR=tmp,
            MODEL_DIR=tmp,
            PI_ADAPTER=str(pi),
            OUT_DIR=tmp,
            PATH=tmp + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        )
        subprocess.run(["bash", HERE / "submit.sh"], env=env, check=True)
        calls = (root / "calls").read_text().splitlines()
        require(
            len(calls) == 3
            and all(
                call.endswith(" " + name)
                and (
                    f"--dependency=afterok:{i} " in call
                    if i
                    else "--dependency" not in call
                )
                for i, (name, call) in enumerate(
                zip(("opsd", "dapo", "qat"), calls)
                )
            ),
            "bad Slurm chain",
        )
        for stage in LIMIT:
            export(pi, root / stage / "final", 64)
        compare(root, lambda path: (0.009, 1.0))
        with (root / "sweep/comparison.csv").open() as f:
            table = list(csv.DictReader(f))
        require(
            len(table) == 8
            and all(x["eligible"] == str(x["arm"] == "A") for x in table),
            "bad KL gate",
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
    mode.add_argument("--stage", choices=("dpo", "rlvr", "warm", "sweep", "opsd", "dapo", "qat"))
    mode.add_argument("--arm", choices=("opsd", "dapo", "qat"),
                      help="Run one upgraded training arm; equivalent to --stage")
    args = parser.parse_args()
    check_bundle()
    if args.self_test:
        self_test()
    else:
        execute(args.arm or args.stage)
